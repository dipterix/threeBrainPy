"""FreeSurfer anatomical labels at tkrRAS positions, by the 3D viewer's rule.

Port of RAVE's `compute_fs_labels` (`rave-pipelines`, module
`electrode_localization`, `R/shared-cores.R`), itself a copy of the viewer's
rule (three-brain-js `getAnatomicalLabelFromPosition.js`,
`LocElectrode.computeFreeSurferLabel` in `localization.js`):

1. The voxel containing the position (nearest voxel center) is used when its
   label is not 0, is in the atlas' preferred index ranges (cortical labels
   over white matter) and does not belong to the other hemisphere.
2. Otherwise, the labels in a box of +-`max_step` mm around the position
   are counted (0 excluded); labels that are preferred and on the right
   hemisphere win if any, and the most frequent label is used, ties going to
   the larger index. A label from the other hemisphere is replaced by its
   counterpart (`ctx-rh-*` -> `ctx-lh-*`, `Right-*` -> `Left-*`, ...).
3. `FSLabel` is the label of the first atlas that has one, in the order
   `aparc.a2009s+aseg`, `aparc+aseg`, `aparc.DKTatlas+aseg`, `aseg`.

Only numpy, nibabel, pandas and the standard library are used.
"""

import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import nibabel as nib
import pandas as pd

from .coregistration import vox2ras as _vox2ras

__all__ = [
    "FS_LABEL_ATLASES", "FS_LABEL_PICK_ORDER", "DEFAULT_LUT_PATH",
    "FreeSurferLUT", "FsLabelAtlas", "load_fs_lut", "load_fs_label_atlas",
    "load_fs_label_atlases", "compute_fs_labels",
]

_RANGES_APARC = (
    (1001, 1035), (2001, 2035), (3001, 3035), (4001, 4035),
    (1101, 1212), (2101, 2212), (3101, 3181), (4101, 4181),
    (3201, 3207), (4201, 4207),
)
_RANGES_A2009S = (
    (11101, 11175), (12101, 12175), (13101, 13175), (14101, 14175),
) + _RANGES_APARC

#: Atlases in the order the viewer computes them (this order is also used to
#: infer the hemisphere): name -> (column suffix, preferred index ranges).
FS_LABEL_ATLASES = (
    ("aseg", "aseg", ()),
    ("aparc+aseg", "aparc_aseg", _RANGES_APARC),
    ("aparc.DKTatlas+aseg", "aparc_DKTatlas_aseg", _RANGES_APARC),
    ("aparc.a2009s+aseg", "aparc_a2009s_aseg", _RANGES_A2009S),
)

#: `FSLabel` is the first of these atlases with a label, else the `aseg` one.
FS_LABEL_PICK_ORDER = ("aparc.a2009s+aseg", "aparc+aseg", "aparc.DKTatlas+aseg", "aseg")

_ATLAS_INFO = dict((name, (column, ranges)) for name, column, ranges in FS_LABEL_ATLASES)

#: The FreeSurfer color look-up table shipped with threebrainpy.
DEFAULT_LUT_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "templates", "lib",
    "threebrain_data-0", "__global_data", "FreeSurferColorLUT.json"))

_RE_RH = re.compile(r"^(ctx|wm|)([_-]?)rh")
_RE_LH = re.compile(r"^(ctx|wm|)([_-]?)lh")
_RE_HEMI = re.compile(r"(lh|rh|left|right)-")


# ---- look-up table ---------------------------------------------------------------

class FreeSurferLUT(object):
    """FreeSurfer label index <-> name, sorted by index."""

    def __init__(self, labels: Dict[int, str]):
        ids = sorted(int(k) for k in labels.keys())
        self.ids = ids
        self.labels = [str(labels[k]) for k in ids]
        self._by_id = dict(zip(ids, self.labels))
        self._by_label = {}
        for k, lbl in zip(ids, self.labels):
            # first (smallest) index wins, as R `match()` on the sorted table
            self._by_label.setdefault(lbl, k)

    def label(self, index) -> str:
        """Name of `index`, or `"Unknown"` if it is not in the table."""
        return self._by_id.get(int(index), "Unknown")

    def index(self, label: str) -> Optional[int]:
        """Smallest index whose name is `label`, or `None`."""
        return self._by_label.get(label, None)

    def __len__(self):
        return len(self.ids)


def _label_text(value) -> str:
    if isinstance(value, (list, tuple)):
        return "".join(str(v) for v in value)
    return str(value)


def load_fs_lut(lut=None) -> FreeSurferLUT:
    """Load a FreeSurfer color look-up table.

    `lut` may be `None` (the table shipped with threebrainpy), a
    `FreeSurferLUT`, a path to a threeBrain color-map JSON (`{"map": {"<id>":
    {"Label": ...}}}`, optionally wrapped in one more object as the shipped
    file is), or a dict of index -> name (or -> `{"Label": name}`).
    """
    if isinstance(lut, FreeSurferLUT):
        return lut
    if lut is None:
        lut = DEFAULT_LUT_PATH
    if isinstance(lut, (str, os.PathLike)):
        with open(os.fspath(lut), "r") as f:
            lut = json.load(f)
    if not isinstance(lut, dict):
        raise ValueError("`lut` must be None, a path, a dict or a FreeSurferLUT.")
    if "map" not in lut and len(lut) == 1:
        inner = next(iter(lut.values()))
        if isinstance(inner, dict) and "map" in inner:
            lut = inner
    if "map" in lut and isinstance(lut["map"], dict):
        lut = lut["map"]
    labels = {}
    for key, item in lut.items():
        if isinstance(item, dict):
            if "Label" not in item:
                continue
            item = item["Label"]
        labels[int(key)] = _label_text(item)
    if not labels:
        raise ValueError("The look-up table has no labels.")
    return FreeSurferLUT(labels)


# ---- atlases ----------------------------------------------------------------------

def _fs_vox2ras_tkr(vox2ras: np.ndarray, shape) -> np.ndarray:
    """FreeSurfer tkrRAS of a volume: rotation/zooms of `vox2ras`, center at dims/2."""
    m3 = vox2ras[:3, :3]
    out = np.eye(4)
    out[:3, :3] = m3
    out[:3, 3] = -m3.dot(np.asarray(shape[:3], dtype=float) / 2.0)
    return out


class FsLabelAtlas(object):
    """An integer label volume with the matrices needed to look labels up.

    Attributes: `data` (3D int32 array), `shape`, `vox2ras` (scanner, as the
    viewer reads the header), `vox2ras_tkr` (the volume's own FreeSurfer
    tkrRAS: same rotation and zooms, volume center at `shape / 2`) and
    `delta` (voxels per millimeter along each index).
    """

    def __init__(self, data, vox2ras, path: Optional[str] = None):
        arr = np.asarray(data)
        if arr.ndim > 3:
            arr = arr.reshape(arr.shape[:3] + (-1,))[..., 0]
        if arr.ndim != 3:
            raise ValueError("Atlas data must be a 3D array, got %d dimensions." % arr.ndim)
        if arr.dtype.kind == "f":
            # R `as.integer`: truncate, NA -> 0 (done by the caller in R)
            arr = np.where(np.isfinite(arr), np.trunc(arr), 0)
        self.data = np.ascontiguousarray(arr.astype(np.int32))
        self.shape = np.array(self.data.shape, dtype=int)
        self.vox2ras = np.asarray(vox2ras, dtype=float).reshape(4, 4)
        self.vox2ras_tkr = _fs_vox2ras_tkr(self.vox2ras, self.shape)
        self.delta = 1.0 / np.sqrt(np.sum(self.vox2ras[:3, :3] ** 2, axis=0))
        self.path = path

    @classmethod
    def from_image(cls, img, path: Optional[str] = None) -> "FsLabelAtlas":
        return cls(np.asanyarray(img.dataobj), _vox2ras(img), path=path)


def load_fs_label_atlas(path) -> FsLabelAtlas:
    """Read one label volume (`.mgz`, `.mgh`, `.nii`, `.nii.gz`)."""
    path = os.fspath(path)
    return FsLabelAtlas.from_image(nib.load(path), path=path)


def load_fs_label_atlases(mri_dir, names=None) -> Dict[str, FsLabelAtlas]:
    """Read the label atlases found in a FreeSurfer `mri` folder.

    For each name (default: the four in `FS_LABEL_ATLASES`) the first of
    `<name>.mgz`, `<name>.nii.gz`, `<name>.nii` is read; missing atlases are
    left out (their labels are then 0 / "Unknown").
    """
    if names is None:
        names = [name for name, _, _ in FS_LABEL_ATLASES]
    out = {}
    if mri_dir is None:
        return out
    mri_dir = os.fspath(mri_dir)
    for name in names:
        for ext in (".mgz", ".nii.gz", ".nii"):
            path = os.path.join(mri_dir, name + ext)
            if os.path.isfile(path):
                out[name] = load_fs_label_atlas(path)
                break
    return out


def _as_atlas(x) -> FsLabelAtlas:
    if isinstance(x, FsLabelAtlas):
        return x
    if isinstance(x, (str, os.PathLike)):
        return load_fs_label_atlas(x)
    if hasattr(x, "dataobj") and hasattr(x, "header"):
        return FsLabelAtlas.from_image(x)
    raise ValueError("Atlases must be FsLabelAtlas objects, nibabel images or paths.")


# ---- the rule ----------------------------------------------------------------------

def _is_preferred(index: int, ranges) -> bool:
    if not ranges:
        return True
    for lo, hi in ranges:
        if lo <= index <= hi:
            return True
    return False


def _is_correct_hemisphere(label: str, hemi: str) -> bool:
    if hemi.startswith("l"):
        return not (_RE_RH.search(label) is not None or "Right" in label)
    if hemi.startswith("r"):
        return not (_RE_LH.search(label) is not None or "Left" in label)
    return True


def _js_round(x):
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def _label_one(ras_to_vox, atlas: FsLabelAtlas, xyz, preferred, hemi: str,
               lut: FreeSurferLUT, max_step: float) -> int:
    vox = ras_to_vox.dot(np.array([xyz[0], xyz[1], xyz[2], 1.0]))[:3]
    dims = atlas.shape
    step = atlas.delta * max_step
    ijk0 = _js_round(vox)
    ijk1 = np.maximum(np.minimum(ijk0, dims - step - 1), step)
    inside = bool(np.all((ijk0 >= 0) & (ijk0 < dims)))
    label_id = 0
    if inside:
        i, j, k = (int(v) for v in ijk0)
        label_id = int(atlas.data[i, j, k])

    if (label_id != 0 and _is_preferred(label_id, preferred)
            and _is_correct_hemisphere(lut.label(label_id), hemi)):
        return label_id

    # search the box around the position, as the viewer does
    ranges = []
    for d in range(3):
        lo = int(_js_round(ijk1[d] - step[d]))
        hi = int(_js_round(ijk1[d] + step[d]))
        idx = np.arange(lo, hi + 1)
        ranges.append(idx[(idx >= 0) & (idx < dims[d])])
    block = atlas.data[np.ix_(ranges[0], ranges[1], ranges[2])]
    block = block[block > 0]
    if block.size == 0:
        return 0
    keys, counts = np.unique(block, return_counts=True)
    keep = np.array([
        _is_correct_hemisphere(lut.label(k), hemi) and _is_preferred(int(k), preferred)
        for k in keys
    ], dtype=bool)
    if keep.any():
        keys = keys[keep]
        counts = counts[keep]
    # ties go to the larger index, like the viewer
    label_id = int(keys[np.nonzero(counts == counts.max())[0][-1]])

    # a label from the other hemisphere becomes its counterpart
    lbl = lut.label(label_id)
    swapped = None
    if hemi.startswith("l"):
        if _RE_RH.search(lbl):
            swapped = _RE_RH.sub(r"\1\2lh", lbl, count=1)
        elif "Right" in lbl:
            swapped = lbl.replace("Right", "Left", 1)
    elif hemi.startswith("r"):
        if _RE_LH.search(lbl):
            swapped = _RE_LH.sub(r"\1\2rh", lbl, count=1)
        elif "Left" in lbl:
            swapped = lbl.replace("Left", "Right", 1)
    if swapped is not None:
        id2 = lut.index(swapped)
        if id2 is not None:
            label_id = int(id2)
    return label_id


def _recycle_hemisphere(hemisphere, n: int) -> List[str]:
    if hemisphere is None or isinstance(hemisphere, str):
        hemisphere = [hemisphere]
    hemisphere = list(hemisphere)
    if not hemisphere:
        hemisphere = ["auto"]
    out = []
    for ii in range(n):
        h = hemisphere[ii % len(hemisphere)]
        if h is None or (isinstance(h, float) and np.isnan(h)):
            h = "auto"
        out.append(str(h).lower())
    return out


def compute_fs_labels(tkr_ras, hemisphere="auto", mri_dir=None, atlases=None,
                      lut=None, norig=None, torig=None,
                      max_step: float = 2.0) -> pd.DataFrame:
    """FreeSurfer labels at tkrRAS positions, for every atlas, by the viewer's rule.

    Parameters
    ----------
    tkr_ras : array-like, n x 3
        Positions in tkrRAS. A row of `(0, 0, 0)` (or with NaN) means "not
        localized": all its labels are 0 / "Unknown" and its hemisphere is
        returned unchanged.
    hemisphere : str or sequence of str
        `"left"`, `"right"` or `"auto"` per row (recycled). Labels from the
        other hemisphere are avoided and swapped to their counterpart. Any
        value other than `"left"`/`"right"` is inferred, as RAVE does: from
        the first atlas label naming a side (`lh-`, `rh-`, `left-`,
        `right-`, in the order `aseg`, `aparc+aseg`, `aparc.DKTatlas+aseg`,
        `aparc.a2009s+aseg`), else from the sign of x; then the labels are
        computed again with it.
    mri_dir : path, optional
        FreeSurfer `mri` folder to read atlases from (`<atlas>.mgz`,
        `.nii.gz`, `.nii`); missing atlases are skipped.
    atlases : dict, optional
        Preloaded atlases (name -> `FsLabelAtlas`, nibabel image or path),
        e.g. from `load_fs_label_atlases`, so repeated calls read each file
        once. Names missing here are read from `mri_dir`.
    lut : optional
        Look-up table, see `load_fs_lut` (default: the shipped table).
    norig, torig : 4x4, optional
        T1 `vox2ras` and `vox2ras-tkr`. When both are given, positions are
        mapped as the viewer places atlas volumes: tkrRAS -> scanner RAS
        (`norig @ inv(torig)`) -> atlas voxel (`inv(atlas vox2ras)`). When
        neither is given, each atlas' own FreeSurfer tkrRAS is used, as
        RAVE's R code does; both agree for atlases on the T1's conformed
        grid.
    max_step : float
        Half-width of the search box in mm (the viewer uses 2).

    Returns
    -------
    pandas.DataFrame
        Columns `Hemisphere`, `FSIndex`, `FSLabel`, then
        `FSIndex_<atlas>` and `FSLabel_<atlas>` for `aparc_a2009s_aseg`,
        `aparc_aseg`, `aparc_DKTatlas_aseg` and `aseg`.
    """
    pts = np.asarray(tkr_ras, dtype=float)
    if pts.size == 0:
        pts = pts.reshape(0, 3)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("`tkr_ras` must be an n x 3 array, got shape %s." % (pts.shape,))
    n = pts.shape[0]
    hemis = _recycle_hemisphere(hemisphere, n)
    table = load_fs_lut(lut)

    if (norig is None) != (torig is None):
        raise ValueError("Give both `norig` and `torig`, or neither.")
    tkr_to_scanner = None
    if norig is not None:
        norig = np.asarray(getattr(norig, "mat", norig), dtype=float).reshape(4, 4)
        torig = np.asarray(getattr(torig, "mat", torig), dtype=float).reshape(4, 4)
        tkr_to_scanner = norig.dot(np.linalg.inv(torig))

    loaded = {}
    if atlases:
        for name, value in atlases.items():
            if name not in _ATLAS_INFO:
                raise ValueError("Unknown atlas %r; expected one of %s." % (
                    name, ", ".join(_ATLAS_INFO)))
            if value is not None:
                loaded[name] = _as_atlas(value)
    missing = [name for name, _, _ in FS_LABEL_ATLASES if name not in loaded]
    if missing and mri_dir is not None:
        loaded.update(load_fs_label_atlases(mri_dir, missing))

    ras_to_vox = {}
    for name, atlas in loaded.items():
        if tkr_to_scanner is None:
            ras_to_vox[name] = np.linalg.inv(atlas.vox2ras_tkr)
        else:
            ras_to_vox[name] = np.linalg.inv(atlas.vox2ras).dot(tkr_to_scanner)

    def labels_at(xyz, hemi):
        ids = {}
        for name, _, preferred in FS_LABEL_ATLASES:
            atlas = loaded.get(name)
            if atlas is None:
                ids[name] = 0
            else:
                ids[name] = _label_one(ras_to_vox[name], atlas, xyz, preferred,
                                       hemi, table, max_step)
        return ids

    rows = []
    for ii in range(n):
        xyz = pts[ii]
        hemi = hemis[ii]
        if np.any(np.isnan(xyz)) or float(np.sum(xyz ** 2)) == 0:
            ids = dict((name, 0) for name, _, _ in FS_LABEL_ATLASES)
        else:
            ids = labels_at(xyz, hemi)
            if hemi not in ("left", "right"):
                # infer the hemisphere from the labels (the viewer's order),
                # then label again with it
                hemi = None
                for name, _, _ in FS_LABEL_ATLASES:
                    m = _RE_HEMI.search(table.label(ids[name]).lower())
                    if m is not None and ids[name] != 0:
                        hemi = "right" if m.group(0).startswith("r") else "left"
                        break
                if hemi is None:
                    hemi = "left" if xyz[0] < 0 else "right"
                ids = labels_at(xyz, hemi)
        picked = "aseg"
        for name in FS_LABEL_PICK_ORDER:
            if name == "aseg" or ids[name] > 0:
                picked = name
                break
        row = {
            "Hemisphere": hemi,
            "FSIndex": int(ids[picked]),
            "FSLabel": "Unknown" if ids[picked] == 0 else table.label(ids[picked]),
        }
        for name in FS_LABEL_PICK_ORDER:
            column = _ATLAS_INFO[name][0]
            row["FSIndex_" + column] = int(ids[name])
            row["FSLabel_" + column] = "Unknown" if ids[name] == 0 else table.label(ids[name])
        rows.append(row)

    columns = ["Hemisphere", "FSIndex", "FSLabel"]
    for name in FS_LABEL_PICK_ORDER:
        column = _ATLAS_INFO[name][0]
        columns += ["FSIndex_" + column, "FSLabel_" + column]
    df = pd.DataFrame(rows, columns=columns)
    for col in columns:
        if col.startswith("FSIndex"):
            df[col] = df[col].astype("int64")
    return df
