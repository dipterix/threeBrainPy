"""Electrode prototypes: find, load, and place device geometry.

An electrode prototype describes one device model (an sEEG shaft, a DBS lead,
a grid, ...) in its own model space: a mesh, the contact centers, and a few
"control points". Placing the device in a subject means matching the model
control points to localized world (tkr-RAS) points with a rigid transform.

This module is a numpy port of the R package `threeBrain`
(`R/class_electrode_proto.R` and `R/utils.R`):

- `prototype_search_paths()`, `list_electrode_prototypes()`,
  `load_prototype()`: where prototype JSON files are found, user folders
  first, then the copy shipped in `threebrainpy/prototypes` (vendored from
  `inst/prototypes` of threeBrain with `tools/sync_prototypes.py`).
- `ElectrodePrototype`: the parsed JSON with numpy attributes.
- `register_points_rigid()`: least-squares rigid fit (Kabsch / SVD).
- `fit_transform()`: R `ElectrodePrototype$set_transform_from_points`,
  including the rank-1 (all control points on one line) handling.
- `contact_positions()`: R `ElectrodePrototype$get_contact_positions`.

Conventions: points are rows (`k x 3`), matrices are `4 x 4` and act on
column vectors (`world = m44 @ [x, y, z, 1]`). Indices stored in the JSON
(`fix_control_index`, `model_control_point_orders`, channel numbers) are
1-based, as in R, and are kept 1-based here.

Only numpy and the standard library are used.
"""

import difflib
import json
import os
import sys
import warnings

import numpy as np

__all__ = [
    "SHIPPED_PROTOTYPE_DIR",
    "default_template_directory",
    "prototype_search_paths",
    "list_electrode_prototypes",
    "load_prototype",
    "ElectrodePrototype",
    "register_points_rigid",
    "fit_transform",
    "contact_positions",
]

SHIPPED_PROTOTYPE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prototypes")
"""Folder with the prototypes shipped in threebrainpy (see `SOURCE.json` there)."""

# Written by tools/sync_prototypes.py next to the shipped prototypes; not a prototype
_SOURCE_JSON = "SOURCE.json"


# ---------------------------------------------------------------------------
# Search paths
# ---------------------------------------------------------------------------

def _windows_documents_dir():
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        # CSIDL_PERSONAL = 5 (the "Documents" folder)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
            return buf.value
    except Exception:
        pass
    profile = os.environ.get("USERPROFILE")
    if profile:
        return os.path.join(profile, "Documents")
    return None


def _r_home():
    """The folder R expands `~` to.

    On Unix this is `HOME`, as in Python. On Windows R uses `R_USER`, then
    `HOME`, then the Documents folder, which is usually not Python's `~`.
    """
    if os.name == "nt":
        for var in ("R_USER", "HOME"):
            value = os.environ.get(var)
            if value:
                return value
        docs = _windows_documents_dir()
        if docs:
            return docs
    return os.path.expanduser("~")


def _rave_three_brain_dir():
    return os.path.join(_r_home(), "rave_data", "others", "three_brain")


def _r_user_data_dir(package):
    """Port of `R_user_dir(package, "data")` (threeBrain R/utils.R, same rules
    as `tools::R_user_dir`)."""
    path = os.environ.get("R_USER_DATA_DIR", "")
    if not path:
        path = os.environ.get("XDG_DATA_HOME", "")
    if not path:
        if os.name == "nt":
            path = os.path.join(os.environ.get("APPDATA", ""), "R", "data")
        elif sys.platform == "darwin":
            path = os.path.join(_r_home(), "Library", "Application Support", "org.R-project.R")
        else:
            path = os.path.join(_r_home(), ".local", "share")
    return os.path.join(path, "R", package)


def _normalize_path(path):
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.exists(path):
        return os.path.realpath(path)
    return path


def default_template_directory():
    """Port of R `threeBrain::default_template_directory()`.

    Returns `~/rave_data/others/three_brain` when that folder exists,
    otherwise `<R_user_dir("threeBrain", "data")>/templates`. The R option
    `threeBrain.template_dir`, which takes precedence in R, lives in the R
    session and is not visible from Python.
    """
    rave_dir = _rave_three_brain_dir()
    if os.path.isdir(rave_dir):
        return _normalize_path(rave_dir)
    return _normalize_path(os.path.join(_r_user_data_dir("threeBrain"), "templates"))


def prototype_search_paths():
    """Folders searched for prototype JSON files, highest priority first.

    Mirrors R `threeBrain:::prototype_search_paths()`:

    1. `~/rave_data/others/three_brain/prototypes`
    2. `default_template_directory()/prototypes`
    3. the prototypes shipped with threebrainpy (R: the installed threeBrain)

    Only existing folders are returned, resolved with `realpath` and without
    duplicates (the first two are the same folder when the RAVE folder
    exists). See `default_template_directory()` about the R option
    `threeBrain.template_dir`.
    """
    candidates = [
        os.path.join(_rave_three_brain_dir(), "prototypes"),
        os.path.join(default_template_directory(), "prototypes"),
        SHIPPED_PROTOTYPE_DIR,
    ]
    paths = []
    seen = set()
    for path in candidates:
        if not os.path.isdir(path):
            continue
        path = os.path.realpath(path)
        key = os.path.normcase(path)
        if key not in seen:
            seen.add(key)
            paths.append(path)
    return paths


def list_electrode_prototypes():
    """Available prototypes as `{UPPER-CASE TYPE: path to the JSON file}`.

    Port of R `list_electrode_prototypes()`: every `*.json` file (any case,
    hidden files ignored) in `prototype_search_paths()`. When a type exists
    in several folders, the earlier (user) folder wins.
    """
    shipped = os.path.normcase(os.path.realpath(SHIPPED_PROTOTYPE_DIR))
    found = {}
    # As in R: walk from the lowest priority and let later folders override
    for root in reversed(prototype_search_paths()):
        is_shipped = os.path.normcase(root) == shipped
        for fname in sorted(os.listdir(root)):
            if fname.startswith(".") or not fname.lower().endswith(".json"):
                continue
            if is_shipped and fname == _SOURCE_JSON:
                continue
            path = os.path.join(root, fname)
            if not os.path.isfile(path):
                continue
            found[fname[:-5].upper()] = path
    return found


def load_prototype(name):
    """Load a prototype by type name (case-insensitive) or JSON file path.

    Returns an `ElectrodePrototype`. Raises `KeyError` when `name` is neither
    a known type (see `list_electrode_prototypes()`) nor an existing file.
    """
    available = list_electrode_prototypes()
    path = available.get(str(name).upper())
    if path is None and os.path.isfile(str(name)):
        path = str(name)
    if path is None:
        close = difflib.get_close_matches(str(name).upper(), list(available), n=3)
        hint = (" Did you mean: %s?" % ", ".join(close)) if close else ""
        raise KeyError(
            "No such electrode geometry prototype: %r.%s %d prototypes are available "
            "(see list_electrode_prototypes()); searched: %s" % (
                name, hint, len(available), ", ".join(prototype_search_paths())))
    return ElectrodePrototype.from_file(path)


# ---------------------------------------------------------------------------
# Prototype data
# ---------------------------------------------------------------------------

def _float_array(value):
    """JSON list (None for R NA) to a flat float array; None when empty."""
    if value is None or isinstance(value, dict):
        return None
    arr = np.array([np.nan if v is None else v for v in np.ravel(np.asarray(value, dtype=object))], dtype=float)
    if arr.size == 0:
        return None
    return arr


def _normalize3(v):
    """R `normalize_vector3`: unit vector, or zeros when the length is 0,
    not finite, or `v` does not have 3 elements."""
    if v is None:
        return np.zeros(3)
    v = np.asarray(v, dtype=float).ravel()
    if v.size != 3:
        return np.zeros(3)
    length = np.sqrt(np.sum(v ** 2))
    if not np.isfinite(length) or length == 0:
        return np.zeros(3)
    return v / length


def _direction(value, what):
    """R active bindings `model_direction` / `model_up`: zeros when missing,
    normalized when non-zero."""
    v = _float_array(value)
    if v is None:
        return np.zeros(3)
    if v.size != 3 or np.any(np.isnan(v)):
        raise ValueError("Electrode %s must have length of 3 and cannot contain NA" % what)
    length = np.sqrt(np.sum(v ** 2))
    if length > 0:
        v = v / length
    return v


def _unique_rows(x):
    """R `unique()` on a matrix: drop repeated rows, keep the first."""
    keep = []
    for i, row in enumerate(x):
        if not any(np.array_equal(row, x[j], equal_nan=True) for j in keep):
            keep.append(i)
    return x[keep]


class ElectrodePrototype(object):
    """An electrode prototype parsed from threeBrain JSON.

    Build one with `load_prototype(name)`, `ElectrodePrototype.from_file(path)`
    or `ElectrodePrototype(dict)`. Parsing follows R
    `ElectrodePrototype$from_list`. Attributes:

    - `data` (dict): the parsed JSON, unchanged. `path`: source file or None.
    - `type` (str): upper-case type name. `name`, `description` (str).
    - `n_channels` (int): number of contacts, R `n_channels`: columns of
      `channel_map`, or `prod(texture_size)` without a channel map. Equals
      `len(data["contact_center"]) // 3`.
    - `contact_center` (`n_channels x 3`): contact centers in model space,
      or None.
    - `contact_sizes` (`n_channels`): contact sizes, 0.1 when not given.
    - `channel_numbers` (`n_channels`, float, NaN = unassigned) or None: the
      channel number of each contact (None in every shipped prototype).
    - `model_control_points` (`k x 3`) or None: model-space control points.
    - `model_control_point_orders` (`k`, float) or None: 1-based contact
      index of each control point; NaN for points that are not contacts.
    - `fix_control_index` (int, 1-based) or None: control point that the fit
      reproduces exactly (otherwise the centroids are matched).
    - `model_direction`, `model_up` (3,): unit vectors or zeros. The device
      axis, and the side a directional lead faces.
    - `world_control_points` (`m x 3`) or None, `world_up` (3,) or None:
      saved localization, if any. As in R, `world_up` is only kept when the
      JSON also has world control points.
    - `transform` (`4 x 4`): model to world (tkr-RAS); stored row-major in
      the JSON.
    - `model_rigid` (bool).
    """

    def __init__(self, data, path=None):
        if not isinstance(data, dict):
            raise TypeError("`data` must be a dict parsed from prototype JSON")
        self.data = data
        self.path = path
        self.type = str(data.get("type") or "").upper()
        self.name = data.get("name") if isinstance(data.get("name"), str) else ""
        description = data.get("description")
        self.description = description if isinstance(description, str) else "No description"

        texture_size = _float_array(data.get("texture_size"))
        if texture_size is None or texture_size.size != 2:
            texture_size = np.array([1.0, 1.0])
        self.texture_size = texture_size.astype(int)
        channel_map = _float_array(data.get("channel_map"))
        if channel_map is None:
            self.n_channels = int(np.prod(self.texture_size))
        else:
            self.n_channels = int(channel_map.size // 4)
        n = self.n_channels

        center = _float_array(data.get("contact_center"))
        if center is None:
            self.contact_center = None
        else:
            if center.size != 3 * n:
                raise ValueError(
                    "Prototype %s: number of contacts (%d) differs from number of channels (%d)"
                    % (self.type, center.size // 3, n))
            self.contact_center = center.reshape(n, 3)

        sizes = _float_array(data.get("contact_sizes"))
        if sizes is None:
            sizes = np.full(n, 0.1)
        elif sizes.size == 1:
            sizes = np.full(n, sizes[0])
        elif sizes.size != n:
            raise ValueError("Prototype %s: number of contact sizes differs from number of channels" % self.type)
        self.contact_sizes = sizes

        numbers = _float_array(data.get("channel_numbers"))
        if numbers is None:
            self.channel_numbers = None
        else:
            cnum = np.full(n, np.nan)
            m = min(n, numbers.size)
            cnum[:m] = numbers[:m]
            self.channel_numbers = cnum

        self.model_control_points = None
        self.model_control_point_orders = None
        self.fix_control_index = None
        mcp = _float_array(data.get("model_control_points"))
        if mcp is not None:
            mcp = _unique_rows(mcp.reshape(-1, 3))
            if mcp.shape[0] < 2:
                raise ValueError("Prototype %s: needs at least 2 unique control points" % self.type)
            fix = _float_array(data.get("fix_control_index"))
            if fix is not None:
                fix = int(fix[0])
                if fix < 1 or fix > mcp.shape[0]:
                    raise ValueError("Prototype %s: invalid `fix_control_index`" % self.type)
            orders = _float_array(data.get("model_control_point_orders"))
            if orders is not None and orders.size != mcp.shape[0]:
                raise ValueError(
                    "Prototype %s: `model_control_point_orders` must have one entry per control point" % self.type)
            self.model_control_points = mcp
            self.model_control_point_orders = orders
            self.fix_control_index = fix

        self.model_direction = _direction(data.get("model_direction"), "direction/normal")
        self.model_up = _direction(data.get("model_up"), "`up` direction")

        wcp = _float_array(data.get("world_control_points"))
        if wcp is not None and wcp.size >= 6:
            self.world_control_points = wcp.reshape(-1, 3)
            self.world_up = _normalize3(_float_array(data.get("world_up")))
        else:
            self.world_control_points = None
            self.world_up = None

        transform = _float_array(data.get("transform"))
        self.transform = np.eye(4) if transform is None else transform.reshape(4, 4)
        self.model_rigid = data.get("model_rigid") is not False

    @classmethod
    def from_file(cls, path):
        """Read a prototype JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f), path=path)

    def __repr__(self):
        return "<ElectrodePrototype %s: %d contacts>" % (self.type, self.n_channels)

    def fit_transform(self, points, up=None, transform=None):
        """Same as `fit_transform(self, points, up, transform)`."""
        return fit_transform(self, points, up=up, transform=transform)

    def contact_positions(self, m44=None, world_points=None, channels=None):
        """Same as `contact_positions(self, m44, world_points, channels)`."""
        return contact_positions(self, m44=m44, world_points=world_points, channels=channels)


# ---------------------------------------------------------------------------
# Rigid placement
# ---------------------------------------------------------------------------

def _cross(x, y):
    x = np.asarray(x, dtype=float)[:3]
    y = np.asarray(y, dtype=float)[:3]
    return np.array([
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ])


def _qr_rank(x, tol=1e-07):
    """Rank as R `qr(x)$rank` computes it (LINPACK `dqrdc2`, limited pivoting).

    A column counts as negligible when its norm, after the Householder steps
    so far, falls below `tol` times its original norm. Ported so that the
    rank-1 branches of `fit_transform` switch exactly where R switches.
    """
    x = np.array(x, dtype=float)
    n, p = x.shape
    if n == 0 or p == 0:
        return 0
    qraux = np.sqrt(np.sum(x ** 2, axis=0))
    work1 = qraux.copy()
    work2 = qraux.copy()
    work2[work2 == 0] = 1.0
    k = p + 1
    for l in range(min(n, p)):
        # move negligible columns to the end (l is 0-based, k is 1-based)
        while not (l + 1 >= k or qraux[l] >= work2[l] * tol):
            for arr in (qraux, work1, work2):
                arr[l:] = np.roll(arr[l:], -1)
            x[:, l:] = np.roll(x[:, l:], -1, axis=1)
            k -= 1
        if l + 1 == n:
            continue
        nrmxl = np.sqrt(np.sum(x[l:, l] ** 2))
        if nrmxl == 0:
            continue
        if x[l, l] != 0:
            nrmxl = np.copysign(nrmxl, x[l, l])
        x[l:, l] = x[l:, l] * (1.0 / nrmxl)
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            t = -np.dot(x[l:, l], x[l:, j]) / x[l, l]
            x[l:, j] = x[l:, j] + t * x[l:, l]
            if qraux[j] == 0:
                continue
            tt = max(1.0 - (abs(x[l, j]) / qraux[j]) ** 2, 0.0)
            if abs(tt) < 1e-6:
                qraux[j] = np.sqrt(np.sum(x[l + 1:, j] ** 2))
                work1[j] = qraux[j]
            else:
                qraux[j] = qraux[j] * np.sqrt(tt)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    return int(min(k - 1, n))


def register_points_rigid(m_cp, t_cp):
    """Rigid transform mapping model points onto target points (least squares).

    Port of R `threeBrain:::register_points_rigid`: SVD of the cross
    covariance of the centered points, with the third axis flipped when
    needed so the result is a proper rotation. `m_cp`, `t_cp`: `k x 3`
    matched rows. Returns a `4 x 4` matrix `m44` with
    `m44 @ [m, 1] ~ [t, 1]`. With collinear points the roll about the line
    is arbitrary; `fit_transform` handles that case.
    """
    m_cp = np.asarray(m_cp, dtype=float)
    t_cp = np.asarray(t_cp, dtype=float)
    m_center = m_cp.mean(axis=0)
    t_center = t_cp.mean(axis=0)
    u, _, vt = np.linalg.svd((m_cp - m_center).T @ (t_cp - t_center))
    t_v = vt.T.copy()
    m_v = u
    if np.linalg.det(t_v) * np.linalg.det(m_v) < 0:
        t_v[:, 2] = -t_v[:, 2]
    m33 = t_v @ m_v.T
    m44 = np.eye(4)
    m44[:3, :3] = m33
    m44[:3, 3] = t_center - m33 @ m_center
    return m44


def fit_transform(proto, points, up=None, transform=None):
    """Rigid model-to-world transform from localized control points.

    Port of R `ElectrodePrototype$set_transform_from_points`; returns the
    new `4 x 4` transform and leaves `proto` unchanged.

    - `points`: `k x 3` world (tkr-RAS) positions, row `i` matching model
      control point `i`; rows with NaN are not localized. At least 2 rows
      must be complete; rows beyond the model control points are ignored.
    - `up`: world direction that the model `up` side of a directional lead
      should face; None uses `proto.world_up`.
    - `transform`: the current transform (R `self$transform`), used for
      collinear control points; None uses `proto.transform`.

    Steps, as in R: rigid least-squares fit of the complete rows
    (`register_points_rigid`). If the used model control points have rank 1
    (all on one line through the origin, e.g. sEEG shafts) and the prototype
    has `model_direction` and a non-parallel `model_up`, the roll about the
    device axis is taken from `transform` (Z angle of a ZYX Euler
    decomposition) instead of the arbitrary SVD roll. The translation then
    makes control point `fix_control_index` land exactly on its world point
    (the centroids when it is not localized). Finally, for rank 1 with a
    non-zero `up`, `model_up`, and `model_direction`, the roll is set so that
    `model_up` faces `up`.
    """
    m_cp_all = proto.model_control_points
    if m_cp_all is None:
        raise ValueError("Prototype %s has no model control points" % getattr(proto, "type", ""))
    t_cp_all = np.asarray(points, dtype=float)
    if t_cp_all.ndim != 2 or t_cp_all.shape[1] != 3:
        raise ValueError("`points` must be a k x 3 array")
    previous = np.asarray(proto.transform if transform is None else transform, dtype=float).reshape(4, 4)
    complete = np.flatnonzero(~np.any(np.isnan(t_cp_all), axis=1))

    m_fixed = None
    t_fixed = None
    if proto.fix_control_index is not None:
        idx = int(proto.fix_control_index) - 1
        # R tests `!sel[[idx]]` here, which indexes the vector of complete
        # rows instead of testing membership; it stops with an error when the
        # fixed point is missing. The intended test is used: fall back to the
        # centroids. Results are identical whenever R succeeds.
        if idx in complete and idx < m_cp_all.shape[0]:
            m_fixed = m_cp_all[idx]
            t_fixed = t_cp_all[idx]

    sel = complete[complete < m_cp_all.shape[0]]
    m_cp = m_cp_all[sel]
    t_cp = t_cp_all[sel]
    n = len(sel)
    if n < 2:
        raise ValueError("Please specify at least 2 or 3 control points to calculate the rigid transform")
    if m_fixed is None:
        m_fixed = m_cp.mean(axis=0)
        t_fixed = t_cp.mean(axis=0)

    if not np.all(np.isfinite(t_cp)):
        raise ValueError("Control points must be finite")
    m44 = register_points_rigid(m_cp, t_cp)
    if not np.all(np.isfinite(m44)):
        if n >= 3:
            raise ValueError(
                "Cannot calculate the transform from control points. "
                "Please make sure the rank of control points is at least 2.")
        warnings.warn("Cannot calculate rotation matrix. More control points are needed.")
        return previous.copy()

    rank = _qr_rank(m_cp)
    model_direction = np.asarray(proto.model_direction, dtype=float)
    model_up = np.asarray(proto.model_up, dtype=float)

    if rank == 1 and np.sum(_cross(model_direction, model_up) ** 2) > 0.5:
        # keep the roll about the device axis from the previous transform
        model_z = _normalize3(model_direction)
        model_x = _normalize3(_cross(model_up, model_z))
        model_y = _normalize3(_cross(model_z, model_x))
        basis = np.column_stack([model_x, model_y, model_z])
        m33 = np.linalg.inv(m44[:3, :3]) @ previous[:3, :3] @ np.linalg.inv(basis)
        m33 = np.clip(m33, -1.0, 1.0)
        # Euler angles, ZYX order. As in R, the gimbal-lock test compares the
        # angle a_y (not the matrix element) with 0.9999999.
        a_y = np.arcsin(-m33[2, 0])
        if abs(a_y) < 0.9999999:
            a_z = np.arctan2(m33[1, 0], m33[0, 0])
        else:
            a_z = np.arctan2(-m33[0, 1], m33[1, 1])
        euler_z = np.array([
            [np.cos(a_z), -np.sin(a_z), 0.0],
            [np.sin(a_z), np.cos(a_z), 0.0],
            [0.0, 0.0, 1.0],
        ])
        m44[:3, :3] = m44[:3, :3] @ euler_z @ basis

    m44[:3, 3] = 0.0
    m44[:3, 3] = t_fixed - (m44 @ np.append(m_fixed, 1.0))[:3]

    if up is None or np.size(up) != 3:
        up = proto.world_up
    up = _normalize3(up)
    if (rank == 1 and np.sum(up ** 2) > 0.5 and np.sum(model_up ** 2) > 0.5
            and np.sum(model_direction ** 2) > 0.5):
        # turn about the device axis so that model_up faces `up`
        model_z = _normalize3(model_direction)
        model_x = _normalize3(_cross(model_up, model_z))
        model_y = _normalize3(_cross(model_z, model_x))
        target_z = _normalize3((m44 @ np.append(model_z, 0.0))[:3])
        target_x = _normalize3(_cross(up, target_z))
        target_y = _normalize3(_cross(target_z, target_x))
        t_basis = np.column_stack([target_x, target_y, target_z])
        m_basis = np.column_stack([model_x, model_y, model_z])
        if _qr_rank(m_basis) == 3 and _qr_rank(t_basis) == 3:
            m44[:3, :3] = t_basis @ np.linalg.inv(m_basis)
            m44[:3, 3] = 0.0
            m44[:3, 3] = t_fixed - (m44 @ np.append(m_fixed, 1.0))[:3]
    return m44


def contact_positions(proto, m44=None, world_points=None, channels=None):
    """World positions of the contacts.

    Port of R `ElectrodePrototype$get_contact_positions`. Returns a
    `len(channels) x 3` array (NaN rows for unknown channels), or None when
    the prototype has no contact centers.

    - `m44`: model-to-world transform (e.g. from `fit_transform`); None uses
      `proto.transform`. Pass `np.eye(4)` for model coordinates.
    - `world_points`: the `k x 3` points given to `fit_transform` (NaN rows
      allowed). A contact that is a control point (see
      `model_control_point_orders`) and was localized gets its localized
      position; other contacts get `m44 @ contact_center`.
    - `channels`: channel numbers to return, looked up in
      `proto.channel_numbers`; None returns every contact in order.

    Differences from R, which are bug fixes: R keeps only the complete rows
    of the world points and then indexes them by control point number, so a
    missing row shifts later contacts onto other contacts' positions; here
    rows stay aligned. Without channel numbers (every shipped prototype) R
    returns NA for all contacts; here contact `i` has channel number `i`.
    """
    center = proto.contact_center
    if center is None:
        return None
    n = proto.n_channels
    cnum = proto.channel_numbers
    if cnum is None:
        cnum = np.arange(1, n + 1, dtype=float)
    if channels is None:
        channels = cnum
    channels = np.asarray(channels, dtype=float).ravel()
    out = np.full((channels.size, 3), np.nan)
    if channels.size == 0:
        return out

    m44 = np.asarray(proto.transform if m44 is None else m44, dtype=float).reshape(4, 4)
    world = (m44 @ np.vstack([center.T, np.ones(n)]))[:3].T
    orders = proto.model_control_point_orders
    wp = None
    if world_points is not None and orders is not None:
        wp = np.asarray(world_points, dtype=float).reshape(-1, 3)

    for i, ch in enumerate(channels):
        if np.isnan(ch):
            continue
        hits = np.flatnonzero(~np.isnan(cnum) & (cnum == ch))
        if hits.size == 0:
            continue
        contact = hits[0]
        if wp is not None:
            cp = np.flatnonzero(orders == contact + 1)
            if cp.size and cp[0] < wp.shape[0] and not np.any(np.isnan(wp[cp[0]])):
                out[i] = wp[cp[0]]
                continue
        out[i] = world[contact]
    return out
