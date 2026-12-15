"""CT-to-MRI coregistration helpers.

The viewer's world space is FreeSurfer tkrRAS. A CT volume is drawn as a
`datacube2` with `trans_space_from="scannerRAS"`, so the viewer first maps CT
voxels to the CT's scanner RAS with the CT header, then applies a 4x4
`trans_mat` that must map CT scanner RAS to tkrRAS. This module reads the
transforms that coregistration tools write and builds that `trans_mat`, using
the same formulas as R `threeBrain` (`brain$localize`, `class_brain.R`).

Functions:

- `read_transform` / `detect_transform_kind`: read a 4x4 from plain text
  (RAVE `CT_IJK_to_MR_RAS.txt`, `CT_RAS_to_MR_RAS.txt`, FSL `flirt -omat`),
  ITK text transform files, or ITK/ANTs binary `.mat` (MATLAB v4).
- `read_matv4`: minimal MATLAB v4 (level 4) reader.
- `itk_affine_to_mat44`, `itk_to_ras`: ITK affine parameters to 4x4, and an
  ANTs (fixed = MRI, moving = CT) affine to CT RAS -> MRI RAS.
- `vox2ras`, `vox2fsl`: voxel-to-world matrices of an image header.
- `ct_trans_mat`: the CT scanner RAS -> tkrRAS `trans_mat`.

Only numpy, nibabel and the standard library are used.
"""

import os
import re
import struct
from typing import Dict, Tuple

import numpy as np
import nibabel as nib

__all__ = [
    "TRANSFORM_KINDS", "CT_SPACES",
    "detect_transform_kind", "read_transform", "read_matv4",
    "itk_affine_to_mat44", "itk_to_ras", "vox2ras", "vox2fsl", "ct_trans_mat",
]

#: Kinds of transform files `read_transform` understands.
TRANSFORM_KINDS = ("text4x4", "itk_text", "itk_mat")

#: Spaces accepted by `ct_trans_mat`.
CT_SPACES = ("resampled", "ijk2ras", "ras2ras", "fsl", "ants")

# LPS <-> RAS (its own inverse)
_LPS_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

_ITK_HEADER = "#Insight Transform File"


# ---- small helpers -----------------------------------------------------------

def _as_mat44(x, what: str = "matrix") -> np.ndarray:
    """Return `x` (array-like, or a `Mat44` with `.mat`) as a float 4x4."""
    if x is None:
        raise ValueError("`%s` is missing (expected a 4x4 matrix)." % what)
    inner = getattr(x, "mat", None)
    if isinstance(inner, np.ndarray):
        x = inner
    m = np.asarray(x, dtype=float)
    if m.size == 16:
        m = m.reshape(4, 4)
    if m.shape != (4, 4):
        raise ValueError(
            "`%s` must be a 4x4 matrix, got shape %s." % (what, tuple(m.shape)))
    if not np.all(np.isfinite(m)):
        raise ValueError("`%s` contains non-finite values." % what)
    return m


def _as_image(x, what: str = "image"):
    """Return a nibabel image from a path or a nibabel image."""
    if x is None:
        raise ValueError("`%s` is missing (expected a path or a nibabel image)." % what)
    if isinstance(x, (str, bytes, os.PathLike)):
        path = os.fspath(x)
        if isinstance(path, bytes):
            path = path.decode()
        if not os.path.exists(path):
            raise ValueError("`%s`: file not found: %s" % (what, path))
        return nib.load(path)
    if hasattr(x, "header") and hasattr(x, "affine") and hasattr(x, "shape"):
        return x
    raise ValueError("`%s` must be a path or a nibabel image, got %r." % (what, type(x)))


def _inv(m: np.ndarray, what: str) -> np.ndarray:
    try:
        return np.linalg.inv(m)
    except np.linalg.LinAlgError:
        raise ValueError("`%s` is singular and cannot be inverted." % what)


# ---- transform files -----------------------------------------------------------

def _read_bytes(path) -> bytes:
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError("Transform file not found: %s" % path)
    with open(path, "rb") as f:
        return f.read()


def _kind_from_bytes(raw: bytes) -> str:
    if raw.startswith(b"MATLAB 5.0") or raw.startswith(b"MATLAB 7.3"):
        raise ValueError(
            "MATLAB v5/v7 .mat files are not supported; ITK/ANTs write MATLAB v4.")
    if b"\x00" in raw:
        return "itk_mat"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "itk_mat"
    stripped = text.lstrip()
    if stripped.startswith(_ITK_HEADER) or re.search(r"^\s*Transform:\s*\S", text, re.M):
        return "itk_text"
    return "text4x4"


def detect_transform_kind(path) -> str:
    """Detect what kind of transform file `path` is, by content.

    Returns one of `"text4x4"` (plain-text 4x4 matrix, e.g. RAVE
    `CT_RAS_to_MR_RAS.txt` or an FSL `flirt -omat` file), `"itk_text"` (ITK
    text transform, `#Insight Transform File V1.0`) or `"itk_mat"` (ITK/ANTs
    binary `.mat`, MATLAB v4). The file extension is ignored because FSL also
    uses `.mat` for its plain-text matrices.
    """
    return _kind_from_bytes(_read_bytes(path))


def _parse_text4x4(text: str) -> np.ndarray:
    lines = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    tokens = [t for t in re.split(r"[\s,;]+", " ".join(lines)) if t]
    try:
        values = [float(t) for t in tokens]
    except ValueError:
        raise ValueError(
            "Plain-text transform must contain only numbers; cannot parse: %r"
            % " ".join(tokens)[:200])
    if len(values) == 12:
        # 3x4 affine without the last row
        values = values + [0.0, 0.0, 0.0, 1.0]
    if len(values) != 16:
        raise ValueError(
            "Plain-text transform must contain 16 numbers (4x4, row-major), got %d."
            % len(values))
    return np.array(values, dtype=float).reshape(4, 4)


def itk_affine_to_mat44(parameters, fixed_parameters=None) -> np.ndarray:
    """Build a 4x4 from ITK 3D affine parameters.

    `parameters` holds 12 numbers: the 3x3 matrix `M` (row-major) followed by
    the translation `t`. `fixed_parameters` is the center `c` (3 numbers,
    default 0). ITK maps `x -> M (x - c) + c + t`, so the 4x4 is
    `[[M, t + c - M c], [0, 0, 0, 1]]`. The result is in LPS; for an ANTs
    registration it maps fixed-image points to moving-image points.
    """
    p = np.asarray(parameters, dtype=float).ravel()
    if p.size != 12:
        raise ValueError(
            "ITK 3D affine needs 12 parameters (9 matrix + 3 translation), got %d."
            % p.size)
    if fixed_parameters is None:
        c = np.zeros(3)
    else:
        c = np.asarray(fixed_parameters, dtype=float).ravel()
        if c.size == 0:
            c = np.zeros(3)
        elif c.size < 3:
            raise ValueError(
                "ITK fixed parameters (center) need 3 numbers, got %d." % c.size)
        else:
            c = c[:3]
    mat = p[:9].reshape(3, 3)
    t = p[9:12]
    out = np.eye(4)
    out[:3, :3] = mat
    out[:3, 3] = t + c - mat.dot(c)
    return out


def _parse_itk_text(text: str) -> np.ndarray:
    blocks = []
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        if key == "Transform":
            current = {"type": value.strip(), "params": None, "fixed": None}
            blocks.append(current)
        elif key in ("Parameters", "FixedParameters"):
            if current is None:
                raise ValueError("ITK transform file: '%s' before 'Transform:'." % key)
            try:
                nums = [float(v) for v in value.split()]
            except ValueError:
                raise ValueError("ITK transform file: cannot parse %s: %r" % (key, value))
            current["params" if key == "Parameters" else "fixed"] = nums
    # composite headers carry no parameters
    blocks = [b for b in blocks if not b["type"].startswith("CompositeTransform")]
    affine = [b for b in blocks if b["params"] is not None and len(b["params"]) == 12]
    if len(affine) == 1 and len(blocks) == 1:
        return itk_affine_to_mat44(affine[0]["params"], affine[0]["fixed"])
    if not blocks:
        raise ValueError("ITK transform file contains no transform.")
    types = ", ".join("%s (%s parameters)" % (
        b["type"], "no" if b["params"] is None else len(b["params"])) for b in blocks)
    raise ValueError(
        "Only a single 3D affine ITK transform (12 parameters) is supported; found: %s"
        % types)


# MATLAB v4 precision digit -> numpy dtype (without byte order)
_MATV4_DTYPES = {0: "f8", 1: "f4", 2: "i4", 3: "i2", 4: "u2", 5: "u1"}


def read_matv4(source) -> Dict[str, np.ndarray]:
    """Read every variable of a MATLAB v4 (level 4) `.mat` file.

    `source` is a path or the file content as bytes. Each variable starts
    with five int32 (`type`, `mrows`, `ncols`, `imagf`, `namlen`), then the
    name (`namlen` bytes, NUL-terminated), then the real part (and the
    imaginary part if `imagf`) stored column-major. `type` is `MOPT`:
    `M` is the byte order (0 little-endian, 1 big-endian), `O` is 0, `P` the
    precision (0 double, 1 single, 2 int32, 3 int16, 4 uint16, 5 uint8) and
    `T` the matrix type (0 numeric, 1 text; 2 sparse is not supported).

    Returns a dict of name -> 2D array (`mrows` x `ncols`).
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        raw = _read_bytes(source)
    out = {}
    pos = 0
    n = len(raw)
    while pos < n:
        if n - pos < 20:
            if raw[pos:].strip(b"\x00") == b"":
                break
            raise ValueError("MATLAB v4: truncated header at byte %d." % pos)
        endian = None
        for order in ("<", ">"):
            mopt = struct.unpack(order + "i", raw[pos:pos + 4])[0]
            if 0 <= mopt <= 9999:
                m_digit = mopt // 1000
                if (order == "<" and m_digit == 0) or (order == ">" and m_digit == 1):
                    endian = order
                    break
        if endian is None:
            raise ValueError(
                "MATLAB v4: unsupported or invalid type field at byte %d "
                "(only IEEE little/big-endian files are supported)." % pos)
        mopt, mrows, ncols, imagf, namlen = struct.unpack(endian + "5i", raw[pos:pos + 20])
        o_digit = (mopt // 100) % 10
        p_digit = (mopt // 10) % 10
        t_digit = mopt % 10
        if o_digit != 0 or p_digit not in _MATV4_DTYPES:
            raise ValueError("MATLAB v4: unsupported type code %d." % mopt)
        if t_digit == 2:
            raise ValueError("MATLAB v4: sparse matrices are not supported.")
        if mrows < 0 or ncols < 0 or namlen < 0:
            raise ValueError("MATLAB v4: invalid header at byte %d." % pos)
        pos += 20
        name = raw[pos:pos + namlen].split(b"\x00", 1)[0].decode("latin-1")
        pos += namlen
        dtype = np.dtype(endian + _MATV4_DTYPES[p_digit])
        count = mrows * ncols
        nbytes = count * dtype.itemsize
        if pos + nbytes * (2 if imagf else 1) > n:
            raise ValueError("MATLAB v4: variable %r is truncated." % name)
        real = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
        pos += nbytes
        values = real.astype(float)
        if imagf:
            imag = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
            pos += nbytes
            values = values + 1j * imag.astype(float)
        out[name] = values.reshape((mrows, ncols), order="F")
    return out


def _parse_itk_mat(raw: bytes) -> np.ndarray:
    variables = read_matv4(raw)
    fixed = variables.get("fixed")
    candidates = [(k, v) for k, v in variables.items() if k != "fixed"]
    if not candidates:
        raise ValueError("ITK .mat file contains no transform parameters.")
    if len(candidates) > 1:
        raise ValueError(
            "ITK .mat file contains several transforms (%s); only one 3D affine is "
            "supported." % ", ".join(k for k, _ in candidates))
    name, params = candidates[0]
    if np.iscomplexobj(params) or params.size != 12:
        raise ValueError(
            "Unsupported ITK transform %r with %d parameters; only 3D affine "
            "transforms (12 parameters) are supported." % (name, params.size))
    return itk_affine_to_mat44(
        np.real(params).ravel(order="F"),
        None if fixed is None else np.real(fixed).ravel(order="F"))


def read_transform(path, return_kind: bool = False):
    """Read a 4x4 transform matrix from a file.

    Supported (detected by content, see `detect_transform_kind`):

    - `"text4x4"`: 16 numbers, row-major, separated by whitespace, commas or
      semicolons; `#` starts a comment. RAVE `CT_IJK_to_MR_RAS.txt` /
      `CT_RAS_to_MR_RAS.txt` and FSL `flirt -omat` files are of this kind.
      Twelve numbers (a 3x4 affine) get the row `0 0 0 1` appended.
    - `"itk_text"`: ITK text transform file with one 3D affine.
    - `"itk_mat"`: ITK/ANTs binary `.mat` (MATLAB v4), e.g.
      `ANTs_0GenericAffine.mat`.

    For ITK files the raw ITK matrix is returned: LPS coordinates, and (for
    ANTs registration output) it maps fixed-image points to moving-image
    points. Use `itk_to_ras` to get moving RAS -> fixed RAS.

    Returns the 4x4 float array, or `(matrix, kind)` if `return_kind`.
    """
    raw = _read_bytes(path)
    kind = _kind_from_bytes(raw)
    if kind == "itk_mat":
        mat = _parse_itk_mat(raw)
    else:
        text = raw.decode("utf-8-sig")
        if kind == "itk_text":
            mat = _parse_itk_text(text)
        else:
            mat = _parse_text4x4(text)
    if return_kind:
        return mat, kind
    return mat


def itk_to_ras(m) -> np.ndarray:
    """Convert an ITK/ANTs affine (LPS, fixed -> moving) to moving RAS -> fixed RAS.

    For an ANTs run with fixed = MRI and moving = CT this returns the matrix
    mapping CT scanner RAS to MRI scanner RAS: `F @ inv(m) @ F` with
    `F = diag(-1, -1, 1, 1)`, the same as RAVE's `CT_RAS_to_MR_RAS.txt`
    (`ravecore::ants_coreg`).
    """
    m = _as_mat44(m, "m")
    return _LPS_RAS.dot(_inv(m, "m")).dot(_LPS_RAS)


# ---- image matrices ------------------------------------------------------------

def vox2ras(img) -> np.ndarray:
    """Voxel (0-based IJK) to scanner RAS matrix of an image, as the viewer reads it.

    NIfTI: the sform when `sform_code > 0`, else the qform computed from the
    quaternion fields (even when `qform_code` is 0, as three-brain-js does).
    This equals nibabel's `img.affine` except when both codes are 0, where
    nibabel substitutes a centered, x-flipped default. Other formats (MGH):
    `img.affine`.
    """
    img = _as_image(img, "img")
    hdr = img.header
    if isinstance(hdr, nib.nifti1.Nifti1Header):
        if int(hdr["sform_code"]) <= 0 and int(hdr["qform_code"]) <= 0:
            return np.asarray(hdr.get_qform(coded=False), dtype=float)
    aff = img.affine
    if aff is None:
        raise ValueError("The image has no affine.")
    return np.asarray(aff, dtype=float)


def _pixdim(img) -> np.ndarray:
    hdr = img.header
    if isinstance(hdr, nib.analyze.AnalyzeHeader):
        # raw header pixdim[1:4], as R `nii@pixdim[2:4]`
        return np.asarray(hdr["pixdim"][1:4], dtype=float)
    zooms = list(hdr.get_zooms()[:3])
    zooms += [1.0] * (3 - len(zooms))
    return np.asarray(zooms, dtype=float)


def vox2fsl(img) -> np.ndarray:
    """FSL "scaled mm" voxel-to-world matrix (`flirt` coordinates) of an image.

    Port of R `threeBrain` `read_nii2(...)$get_IJK_to_FSL()`: start from
    `diag(pixdim[1:3], 1)` (raw header pixdim); if the voxel-to-RAS matrix
    has a positive determinant (neurological storage), prepend the x flip
    `[[-1, 0, 0, (nx - 1) * pixdim_x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]`.
    The determinant is taken of `vox2ras(img)`.
    """
    img = _as_image(img, "img")
    pixdim = _pixdim(img)
    shape = tuple(img.shape) + (1, 1, 1)
    out = np.diag([pixdim[0], pixdim[1], pixdim[2], 1.0])
    if np.linalg.det(vox2ras(img)) > 0:
        flip = np.array([
            [-1.0, 0.0, 0.0, (shape[0] - 1) * pixdim[0]],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        out = flip.dot(out)
    return out


# ---- CT trans_mat ----------------------------------------------------------------

def _load_transform(transform) -> Tuple[np.ndarray, str]:
    if isinstance(transform, (str, bytes, os.PathLike)):
        mat, kind = read_transform(transform, return_kind=True)
        return mat, kind
    return _as_mat44(transform, "transform"), "array"


def ct_trans_mat(ct_img, norig, torig, space: str = "resampled",
                 transform=None, mri_img=None, invert: bool = False) -> np.ndarray:
    """The `trans_mat` that maps CT scanner RAS to tkrRAS.

    Parameters
    ----------
    ct_img : str, path-like or nibabel image
        The CT as given to the viewer (its header affine defines CT scanner
        RAS). Needed for `"ijk2ras"` and `"fsl"`; may be `None` otherwise.
    norig, torig : 4x4
        T1 `vox2ras` (scanner) and `vox2ras-tkr` (FreeSurfer `orig.mgz`).
    space : str
        What `transform` is:

        - `"resampled"`: the CT is already in MRI scanner space; no
          transform. Result: `Torig @ inv(Norig)`.
        - `"ijk2ras"`: CT voxel IJK -> MRI scanner RAS (RAVE
          `CT_IJK_to_MR_RAS.txt`). `Torig @ inv(Norig) @ T @ inv(CT_vox2ras)`.
        - `"ras2ras"`: CT scanner RAS -> MRI scanner RAS (RAVE
          `CT_RAS_to_MR_RAS.txt`). `Torig @ inv(Norig) @ T`.
        - `"fsl"`: `flirt -in CT -ref MRI -omat T`; needs `mri_img`.
          `Torig @ inv(Norig) @ MRI_vox2ras @ inv(vox2fsl(MRI)) @ T
          @ vox2fsl(CT) @ inv(CT_vox2ras)`.
        - `"ants"`: ITK/ANTs affine with fixed = MRI, moving = CT (e.g.
          `ANTs_0GenericAffine.mat`); the 4x4 is the raw ITK matrix (LPS,
          fixed -> moving). `Torig @ inv(Norig) @ itk_to_ras(T)`.
    transform : str, path-like or 4x4, optional
        The transform (a file read by `read_transform`, or a matrix).
        Required unless `space="resampled"` (where it is ignored).
    mri_img : str, path-like or nibabel image, optional
        The MRI used as `flirt -ref`; required for `space="fsl"`.
    invert : bool
        The transform goes the other way (e.g. MRI -> CT, or ANTs run with
        the CT as the fixed image); it is inverted before use.

    Returns
    -------
    numpy.ndarray
        4x4; pass `trans_mat.ravel()` (row-major) to the viewer.
    """
    space = str(space).strip().lower()
    if space not in CT_SPACES:
        raise ValueError(
            "`space` must be one of %s, got %r." % (", ".join(CT_SPACES), space))
    norig = _as_mat44(norig, "norig")
    torig = _as_mat44(torig, "torig")
    scanner_to_tkr = torig.dot(_inv(norig, "norig"))
    if space == "resampled":
        return scanner_to_tkr

    if transform is None:
        raise ValueError(
            "`transform` is required for space=%r (a path to the transform file or "
            "a 4x4 matrix)." % space)
    mat, kind = _load_transform(transform)
    if kind in ("itk_text", "itk_mat") and space != "ants":
        raise ValueError(
            "%r is an ITK transform (LPS, fixed -> moving); use space='ants' for it, "
            "not %r." % (os.fspath(transform), space))
    if invert:
        mat = _inv(mat, "transform")

    if space == "ras2ras":
        return scanner_to_tkr.dot(mat)
    if space == "ants":
        return scanner_to_tkr.dot(itk_to_ras(mat))

    if ct_img is None:
        raise ValueError("`ct_img` is required for space=%r." % space)
    ct = _as_image(ct_img, "ct_img")
    ct_vox2ras_inv = _inv(vox2ras(ct), "CT vox2ras")
    if space == "ijk2ras":
        return scanner_to_tkr.dot(mat).dot(ct_vox2ras_inv)

    # fsl
    if mri_img is None:
        raise ValueError(
            "`mri_img` (the MRI used as flirt -ref) is required for space='fsl'.")
    mri = _as_image(mri_img, "mri_img")
    return (scanner_to_tkr
            .dot(vox2ras(mri))
            .dot(_inv(vox2fsl(mri), "MRI vox2fsl"))
            .dot(mat)
            .dot(vox2fsl(ct))
            .dot(ct_vox2ras_inv))
