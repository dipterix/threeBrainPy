"""Tests for threebrainpy.core.coregistration.

The R golden values (GOLDEN_FSL) come from tools/golden_fsl.R, which runs R
`threeBrain` internals on the synthetic images built by
`write_golden_inputs()` below. To regenerate:

    python tests/test_coregistration.py --write-golden-inputs DIR
    Rscript tools/golden_fsl.R DIR

and paste the printed JSON into GOLDEN_FSL.
"""

import json
import os
import struct
import sys

import numpy as np
import nibabel as nib
import pytest

from threebrainpy.core.coregistration import (
    ct_trans_mat, detect_transform_kind, itk_affine_to_mat44, itk_to_ras,
    read_matv4, read_transform, vox2fsl, vox2ras,
)

F = np.diag([-1.0, -1.0, 1.0, 1.0])


# ---- synthetic inputs shared with tools/golden_fsl.R ---------------------------

def _rot(axis, deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _affine(rot3, pixdim, offset):
    out = np.eye(4)
    out[:3, :3] = rot3.dot(np.diag(pixdim))
    out[:3, 3] = offset
    return out


# positive determinant (neurological storage), oblique
GOLDEN_POS = dict(
    shape=(7, 6, 5), pixdim=(0.9, 1.1, 1.3),
    affine=_affine(_rot("z", 10).dot(_rot("x", 5)), (0.9, 1.1, 1.3), (-30.5, 12.25, 4.0)),
)
# negative determinant (radiological storage), oblique
GOLDEN_NEG = dict(
    shape=(6, 8, 4), pixdim=(1.2, 0.8, 2.0),
    affine=_affine(_rot("y", -7).dot(_rot("z", 3)).dot(np.diag([-1.0, 1.0, 1.0])),
                   (1.2, 0.8, 2.0), (25.0, -18.5, 40.75)),
)
GOLDEN_NORIG = np.array([
    [-1.0, 0.0, 0.0, 130.5], [0.0, 0.0, 1.0, -110.25],
    [0.0, -1.0, 0.0, 125.0], [0.0, 0.0, 0.0, 1.0]])
GOLDEN_TORIG = np.array([
    [-1.0, 0.0, 0.0, 128.0], [0.0, 0.0, 1.0, -128.0],
    [0.0, -1.0, 0.0, 128.0], [0.0, 0.0, 0.0, 1.0]])
GOLDEN_T_FSL = np.array([
    [0.99, -0.05, 0.02, 3.5], [0.04, 0.98, -0.1, -2.25],
    [-0.03, 0.11, 0.97, 7.0], [0.0, 0.0, 0.0, 1.0]])


def _make_nifti(spec):
    shape = spec["shape"]
    data = (np.arange(int(np.prod(shape))) % 100).reshape(shape).astype(np.int16)
    img = nib.Nifti1Image(data, spec["affine"])
    img.header.set_sform(spec["affine"], code=1)
    img.header.set_qform(spec["affine"], code=1)
    img.header.set_zooms(spec["pixdim"])
    return img


def write_golden_inputs(directory):
    """Write pos.nii.gz, neg.nii.gz and inputs.json for tools/golden_fsl.R."""
    os.makedirs(directory, exist_ok=True)
    pos = os.path.join(directory, "pos.nii.gz")
    neg = os.path.join(directory, "neg.nii.gz")
    nib.save(_make_nifti(GOLDEN_POS), pos)
    nib.save(_make_nifti(GOLDEN_NEG), neg)
    with open(os.path.join(directory, "inputs.json"), "w") as f:
        json.dump({
            "norig": GOLDEN_NORIG.tolist(), "torig": GOLDEN_TORIG.tolist(),
            "transform": GOLDEN_T_FSL.tolist(),
        }, f)
    return pos, neg


# Output of `Rscript tools/golden_fsl.R DIR` (threeBrain 1.3.0.92); matrices
# are lists of rows. Header values are float32, hence the 1e-6 tolerances.
GOLDEN_FSL = {
    "pos": {
        "vox2ras": [
            [0.886326968669891, -0.190286129713058, 0.0196747668087482, -30.5],
            [0.156283363699913, 1.07916629314423, -0.111581146717072, 12.25],
            [0, 0.095871314406395, 1.2950531244278, 4],
            [0, 0, 0, 1]],
        "vox2fsl": [
            [-0.899999976158142, 0, 0, 5.39999985694885],
            [0, 1.10000002384186, 0, 0],
            [0, 0, 1.29999995231628, 0],
            [0, 0, 0, 1]],
    },
    "neg": {
        "vox2ras": [
            [-1.18942308425903, -0.0415566824376583, -0.243738681077957, 25],
            [-0.0628031492233276, 0.79890364408493, 0, -18.5],
            [-0.146042793989182, -0.00510251894593239, 1.98509228229523, 40.75],
            [0, 0, 0, 1]],
        "vox2fsl": [
            [1.20000004768372, 0, 0, 0],
            [0, 0.800000011920929, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 1]],
    },
    "trans_mat_ct_pos_mri_neg": [
        [0.965353598590755, 0.167050610808219, -0.133622713014904, 40.9356909253554],
        [-0.15958808639818, 0.973410694304845, -0.0150020335184128, -55.4758858527208],
        [0.143915757362085, 0.0506049309779735, 0.966817932573299, 49.3756734001184],
        [0, 0, 0, 1]],
    "trans_mat_ct_neg_mri_pos": [
        [0.97833990038813, -0.0670485437114476, 0.132500263519232, -61.7319840099916],
        [0.10157015052839, 0.966171996078858, -0.173752532678389, 14.4370682673286],
        [-0.100663480997408, 0.19610846115527, 0.952424779187381, -18.8894533736894],
        [0, 0, 0, 1]],
}


# ---- plain-text 4x4 ------------------------------------------------------------

def test_text4x4_whitespace_comma_comment(tmp_path):
    p = tmp_path / "CT_RAS_to_MR_RAS.txt"
    p.write_text(
        "# a comment\n"
        "1 0 0 1.5\n"
        "0, 1, 0, -2\n"
        "0\t0 1 3e1   \n"
        "0 0 0 1\n")
    m, kind = read_transform(str(p), return_kind=True)
    assert kind == "text4x4"
    assert detect_transform_kind(str(p)) == "text4x4"
    np.testing.assert_array_equal(
        m, [[1, 0, 0, 1.5], [0, 1, 0, -2], [0, 0, 1, 30], [0, 0, 0, 1]])


def test_text4x4_fsl_mat_extension_and_3x4(tmp_path):
    # FSL flirt writes plain text with a .mat extension
    p = tmp_path / "ct2t1.mat"
    p.write_text("0.5  0  0  1  \n0  0.5  0  2  \n0  0  0.5  3  \n0  0  0  1  \n")
    m, kind = read_transform(p, return_kind=True)
    assert kind == "text4x4"
    np.testing.assert_array_equal(np.diag(m), [0.5, 0.5, 0.5, 1])
    p2 = tmp_path / "three_rows.txt"
    p2.write_text("1 0 0 4\n0 1 0 5\n0 0 1 6\n")
    np.testing.assert_array_equal(read_transform(p2)[:, 3], [4, 5, 6, 1])


def test_text4x4_errors(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="16 numbers"):
        read_transform(p)
    p.write_text("1 2 3 x\n")
    with pytest.raises(ValueError, match="only numbers"):
        read_transform(p)
    with pytest.raises(ValueError, match="not found"):
        read_transform(tmp_path / "missing.txt")


# ---- ITK -----------------------------------------------------------------------

ITK_PARAMS = [0.9, -0.1, 0.05, 0.12, 1.1, -0.2, 0.03, 0.15, 0.95, 4.0, -3.0, 2.5]
ITK_FIXED = [10.0, -20.0, 30.0]


def _expected_itk():
    mat = np.array(ITK_PARAMS[:9]).reshape(3, 3)
    t = np.array(ITK_PARAMS[9:])
    c = np.array(ITK_FIXED)
    out = np.eye(4)
    out[:3, :3] = mat
    out[:3, 3] = t + c - mat.dot(c)
    return out


def test_itk_offset_math():
    m = itk_affine_to_mat44(ITK_PARAMS, ITK_FIXED)
    np.testing.assert_allclose(m, _expected_itk(), atol=1e-12)
    # ITK: x -> M (x - c) + c + t
    x = np.array([1.0, 2.0, 3.0])
    mat = np.array(ITK_PARAMS[:9]).reshape(3, 3)
    want = mat.dot(x - ITK_FIXED) + ITK_FIXED + ITK_PARAMS[9:]
    np.testing.assert_allclose(m.dot(np.append(x, 1))[:3], want, atol=1e-12)
    # no center
    np.testing.assert_allclose(itk_affine_to_mat44(ITK_PARAMS)[:3, 3], ITK_PARAMS[9:])
    with pytest.raises(ValueError, match="12 parameters"):
        itk_affine_to_mat44([1, 2, 3])


def test_itk_text(tmp_path):
    p = tmp_path / "ants.txt"
    p.write_text(
        "#Insight Transform File V1.0\n"
        "#Transform 0\n"
        "Transform: AffineTransform_double_3_3\n"
        "Parameters: %s\n"
        "FixedParameters: %s\n" % (
            " ".join(repr(v) for v in ITK_PARAMS), " ".join(repr(v) for v in ITK_FIXED)))
    m, kind = read_transform(p, return_kind=True)
    assert kind == "itk_text"
    np.testing.assert_allclose(m, _expected_itk(), atol=1e-12)


def test_itk_text_unsupported(tmp_path):
    p = tmp_path / "euler.tfm"
    p.write_text(
        "#Insight Transform File V1.0\n#Transform 0\n"
        "Transform: Euler3DTransform_double_3_3\n"
        "Parameters: 0 0 0 1 2 3\nFixedParameters: 0 0 0 0\n")
    with pytest.raises(ValueError, match="single 3D affine"):
        read_transform(p)


def _matv4_var(name, values, endian, precision):
    """One MATLAB v4 variable (column vector), hand-encoded."""
    m_digit = 0 if endian == "<" else 1
    p_digit = {"d": 0, "f": 1}[precision]
    type_code = m_digit * 1000 + p_digit * 10
    name_b = name.encode("ascii") + b"\x00"
    head = struct.pack(endian + "5i", type_code, len(values), 1, 0, len(name_b))
    body = struct.pack(endian + "%d%s" % (len(values), precision), *values)
    return head + name_b + body


@pytest.mark.parametrize("endian,precision", [("<", "f"), ("<", "d"), (">", "d"), (">", "f")])
def test_matv4_reader_both_endians(tmp_path, endian, precision):
    name = "AffineTransform_%s_3_3" % ("float" if precision == "f" else "double")
    raw = (_matv4_var(name, ITK_PARAMS, endian, precision)
           + _matv4_var("fixed", ITK_FIXED, endian, precision))
    variables = read_matv4(raw)
    assert sorted(variables) == sorted([name, "fixed"])
    assert variables[name].shape == (12, 1)
    tol = 1e-6 if precision == "f" else 1e-15
    np.testing.assert_allclose(variables[name][:, 0], ITK_PARAMS, rtol=tol)
    np.testing.assert_allclose(variables["fixed"][:, 0], ITK_FIXED, rtol=tol)

    p = tmp_path / "ANTs_0GenericAffine.mat"
    p.write_bytes(raw)
    assert detect_transform_kind(p) == "itk_mat"
    m, kind = read_transform(p, return_kind=True)
    assert kind == "itk_mat"
    np.testing.assert_allclose(m, _expected_itk(), atol=1e-5 if precision == "f" else 1e-12)


def test_matv4_column_major():
    # a 2 x 3 matrix [[1, 2, 3], [4, 5, 6]] is stored column-major
    name_b = b"m\x00"
    raw = struct.pack("<5i", 0, 2, 3, 0, len(name_b)) + name_b + struct.pack(
        "<6d", 1, 4, 2, 5, 3, 6)
    np.testing.assert_array_equal(read_matv4(raw)["m"], [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError):
        read_matv4(raw[:-4])


def test_itk_to_ras_translation():
    # ANTs: fixed = MRI, moving = CT; m maps MRI LPS -> CT LPS
    m = np.eye(4)
    m[:3, 3] = [1.0, 2.0, 3.0]
    ct_to_mri = itk_to_ras(m)
    # an MRI point q (RAS) is CT point F m F q; check the round trip
    q_ras = np.array([10.0, -5.0, 7.0, 1.0])
    ct_ras = F.dot(m.dot(F.dot(q_ras)))
    np.testing.assert_allclose(ct_ras[:3], [9.0, -7.0, 10.0])
    np.testing.assert_allclose(ct_to_mri.dot(ct_ras), q_ras, atol=1e-12)
    np.testing.assert_allclose(ct_to_mri[:3, 3], [1.0, 2.0, -3.0])


def test_itk_to_ras_rotation_with_center():
    m = itk_affine_to_mat44(
        list(_rot("z", 30).dot(_rot("x", -12)).ravel()) + [5.0, -1.0, 2.0],
        [3.0, 4.0, -6.0])
    ct_to_mri = itk_to_ras(m)
    for q in ([0.0, 0.0, 0.0], [12.0, -30.0, 8.5], [-40.0, 22.0, -15.0]):
        q_ras = np.append(q, 1.0)
        ct_ras = F.dot(m.dot(F.dot(q_ras)))
        np.testing.assert_allclose(ct_to_mri.dot(ct_ras), q_ras, atol=1e-10)
    np.testing.assert_allclose(itk_to_ras(m), F.dot(np.linalg.inv(m)).dot(F))


# ---- vox2ras / vox2fsl ---------------------------------------------------------

def _save_with_codes(path, sform, sform_code, qform, qform_code):
    hdr = nib.Nifti1Header()
    hdr.set_data_shape((4, 5, 6))
    hdr.set_data_dtype(np.int16)
    hdr.set_sform(sform, code=sform_code)
    hdr.set_qform(qform, code=qform_code)
    # affine=None keeps the header's codes when saving
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), np.int16), None, hdr), str(path))
    loaded = nib.load(str(path))
    assert int(loaded.header["sform_code"]) == sform_code
    assert int(loaded.header["qform_code"]) == qform_code
    return loaded


def test_vox2ras_header_rule(tmp_path):
    aff = _affine(_rot("x", 20), (2.0, 3.0, 4.0), (1.0, 2.0, 3.0))
    q = _affine(np.eye(3), (2.0, 3.0, 4.0), (5.0, 6.0, 7.0))
    # sform_code > 0 -> sform (also when the qform code is "better")
    img = _save_with_codes(tmp_path / "s.nii", aff, 2, q, 1)
    np.testing.assert_allclose(vox2ras(str(tmp_path / "s.nii")), aff, atol=1e-6)
    np.testing.assert_allclose(vox2ras(img), img.affine)
    # sform_code 0 -> qform
    _save_with_codes(tmp_path / "q.nii", aff, 0, q, 1)
    np.testing.assert_allclose(vox2ras(tmp_path / "q.nii"), q, atol=1e-6)
    # both codes 0 -> qform from the quaternion fields (as three-brain-js),
    # not nibabel's centered default affine
    loaded = _save_with_codes(tmp_path / "z.nii", aff, 0, q, 0)
    np.testing.assert_allclose(vox2ras(loaded), q, atol=1e-6)
    assert not np.allclose(loaded.affine, vox2ras(loaded))


def test_vox2fsl_simple(tmp_path):
    # det > 0 (RAS storage): x flip with (nx - 1) * dx
    img = nib.Nifti1Image(np.zeros((10, 4, 3), np.int16), np.diag([2.0, 3.0, 4.0, 1.0]))
    want = np.array([[-2.0, 0, 0, 18.0], [0, 3.0, 0, 0], [0, 0, 4.0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(vox2fsl(img), want)
    # det < 0 (LAS storage): just the scaling
    img = nib.Nifti1Image(np.zeros((10, 4, 3), np.int16), np.diag([-2.0, 3.0, 4.0, 1.0]))
    np.testing.assert_allclose(vox2fsl(img), np.diag([2.0, 3.0, 4.0, 1.0]))


@pytest.fixture(scope="module")
def golden_files(tmp_path_factory):
    return write_golden_inputs(str(tmp_path_factory.mktemp("golden")))


def test_vox2fsl_matches_r_threebrain(golden_files):
    pos, neg = golden_files
    assert np.linalg.det(vox2ras(pos)) > 0
    assert np.linalg.det(vox2ras(neg)) < 0
    np.testing.assert_allclose(vox2ras(pos), GOLDEN_FSL["pos"]["vox2ras"], atol=1e-6)
    np.testing.assert_allclose(vox2ras(neg), GOLDEN_FSL["neg"]["vox2ras"], atol=1e-6)
    np.testing.assert_allclose(vox2fsl(pos), GOLDEN_FSL["pos"]["vox2fsl"], atol=1e-6)
    np.testing.assert_allclose(vox2fsl(neg), GOLDEN_FSL["neg"]["vox2fsl"], atol=1e-6)


def test_ct_trans_mat_fsl_matches_r_threebrain(golden_files):
    pos, neg = golden_files
    got = ct_trans_mat(pos, GOLDEN_NORIG, GOLDEN_TORIG, "fsl",
                       transform=GOLDEN_T_FSL, mri_img=neg)
    np.testing.assert_allclose(got, GOLDEN_FSL["trans_mat_ct_pos_mri_neg"], atol=1e-6)
    got = ct_trans_mat(neg, GOLDEN_NORIG, GOLDEN_TORIG, "fsl",
                       transform=GOLDEN_T_FSL, mri_img=pos)
    np.testing.assert_allclose(got, GOLDEN_FSL["trans_mat_ct_neg_mri_pos"], atol=1e-6)


# ---- ct_trans_mat ----------------------------------------------------------------

# CT: 0.5 x 0.5 x 1 mm, origin (-10, -20, -30); voxel (4, 6, 2) is at RAS (-8, -17, -28)
CT_AFFINE = np.array([
    [0.5, 0, 0, -10.0], [0, 0.5, 0, -20.0], [0, 0, 1.0, -30.0], [0, 0, 0, 1]])
# CT RAS -> MRI RAS: shift by (1, 2, 3)
A_SHIFT = np.array([[1.0, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
# Norig/Torig: tkrRAS = scanner RAS - c_ras, c_ras = (3, -4, 5)
NORIG = np.array([
    [-1.0, 0, 0, 131.0], [0, 0, 1, -132.0], [0, -1, 0, 133.0], [0, 0, 0, 1]])
TORIG = np.array([
    [-1.0, 0, 0, 128.0], [0, 0, 1, -128.0], [0, -1, 0, 128.0], [0, 0, 0, 1]])
MRI_AFFINE = _affine(_rot("y", 4).dot(np.diag([-1.0, 1.0, 1.0])), (0.9, 0.9, 1.1),
                     (90.0, -100.0, -60.0))


@pytest.fixture(scope="module")
def ct_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("ct")
    ct = nib.Nifti1Image(np.zeros((40, 50, 30), np.int16), CT_AFFINE)
    mri = nib.Nifti1Image(np.zeros((30, 32, 28), np.int16), MRI_AFFINE)
    ct_path, mri_path = str(d / "ct.nii.gz"), str(d / "mri.nii.gz")
    nib.save(ct, ct_path)
    nib.save(mri, mri_path)
    return ct_path, mri_path, d


def _all_spaces(ct_path, mri_path, a, norig, torig):
    """Transforms of every kind that all encode CT RAS -> MRI RAS = `a`."""
    ct_v2r, mri_v2r = vox2ras(ct_path), vox2ras(mri_path)
    return {
        "ras2ras": a,
        "ijk2ras": a.dot(ct_v2r),
        "fsl": vox2fsl(mri_path).dot(np.linalg.inv(mri_v2r)).dot(a).dot(ct_v2r).dot(
            np.linalg.inv(vox2fsl(ct_path))),
        "ants": F.dot(np.linalg.inv(a)).dot(F),
    }


def test_ct_trans_mat_known_point(ct_files):
    ct_path, mri_path, _ = ct_files
    np.testing.assert_allclose(NORIG.dot(np.linalg.inv(TORIG))[:3, 3], [3, -4, 5])
    ijk = np.array([4.0, 6.0, 2.0, 1.0])
    ct_ras = vox2ras(ct_path).dot(ijk)
    np.testing.assert_allclose(ct_ras[:3], [-8, -17, -28])
    # MRI RAS (-7, -15, -25) -> tkrRAS minus c_ras
    want_tkr = np.array([-10.0, -11.0, -30.0])
    for space, t in _all_spaces(ct_path, mri_path, A_SHIFT, NORIG, TORIG).items():
        tm = ct_trans_mat(ct_path, NORIG, TORIG, space, transform=t, mri_img=mri_path)
        np.testing.assert_allclose(tm.dot(ct_ras)[:3], want_tkr, atol=1e-9, err_msg=space)
    # resampled: the CT is already in MRI scanner space
    tm = ct_trans_mat(None, NORIG, TORIG, "resampled")
    np.testing.assert_allclose(tm.dot([-7.0, -15.0, -25.0, 1.0])[:3], want_tkr)


def test_ct_trans_mat_oblique_all_spaces_agree(ct_files):
    ct_path, mri_path, _ = ct_files
    a = _affine(_rot("z", 8).dot(_rot("x", -6)), (1.0, 1.0, 1.0), (2.5, -7.0, 11.0))
    norig = _affine(_rot("y", 3).dot(np.diag([-1.0, 1.0, 1.0])), (1.0, 1.0, 1.0),
                    (120.0, -95.0, 140.0))
    torig = TORIG
    want = torig.dot(np.linalg.inv(norig)).dot(a)
    for space, t in _all_spaces(ct_path, mri_path, a, norig, torig).items():
        got = ct_trans_mat(ct_path, norig, torig, space, transform=t, mri_img=mri_path)
        np.testing.assert_allclose(got, want, atol=1e-9, err_msg=space)
        # the transform the other way, with invert=True
        got = ct_trans_mat(nib.load(ct_path), norig, torig, space,
                           transform=np.linalg.inv(t), mri_img=nib.load(mri_path),
                           invert=True)
        np.testing.assert_allclose(got, want, atol=1e-9, err_msg=space + " inverted")


def test_ct_trans_mat_from_files(ct_files):
    ct_path, mri_path, d = ct_files
    a = _affine(_rot("x", 5), (1.0, 1.0, 1.0), (1.0, -2.0, 3.0))
    want = TORIG.dot(np.linalg.inv(NORIG)).dot(a)
    ts = _all_spaces(ct_path, mri_path, a, NORIG, TORIG)
    for space in ("ras2ras", "ijk2ras", "fsl"):
        p = d / ("%s.txt" % space)
        np.savetxt(str(p), ts[space], fmt="%.17g")
        got = ct_trans_mat(ct_path, NORIG, TORIG, space, transform=str(p), mri_img=mri_path)
        np.testing.assert_allclose(got, want, atol=1e-9, err_msg=space)
    # ANTs binary affine (fixed = MRI, moving = CT)
    itk = ts["ants"]
    params = list(itk[:3, :3].ravel()) + list(itk[:3, 3])
    p = d / "ANTs_0GenericAffine.mat"
    p.write_bytes(_matv4_var("AffineTransform_double_3_3", params, "<", "d")
                  + _matv4_var("fixed", [0.0, 0.0, 0.0], "<", "d"))
    got = ct_trans_mat(ct_path, NORIG, TORIG, "ants", transform=p)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_ct_trans_mat_validation(ct_files):
    ct_path, mri_path, d = ct_files
    with pytest.raises(ValueError, match="space"):
        ct_trans_mat(ct_path, NORIG, TORIG, "mni")
    for space in ("ijk2ras", "ras2ras", "fsl", "ants"):
        with pytest.raises(ValueError, match="transform"):
            ct_trans_mat(ct_path, NORIG, TORIG, space)
    with pytest.raises(ValueError, match="mri_img"):
        ct_trans_mat(ct_path, NORIG, TORIG, "fsl", transform=np.eye(4))
    with pytest.raises(ValueError, match="ct_img"):
        ct_trans_mat(None, NORIG, TORIG, "ijk2ras", transform=np.eye(4))
    with pytest.raises(ValueError, match="4x4"):
        ct_trans_mat(ct_path, NORIG, TORIG, "ras2ras", transform=np.eye(3))
    with pytest.raises(ValueError, match="norig"):
        ct_trans_mat(ct_path, None, TORIG, "resampled")
    p = d / "itk.txt"
    p.write_text("#Insight Transform File V1.0\nTransform: AffineTransform_double_3_3\n"
                 "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n")
    with pytest.raises(ValueError, match="space='ants'"):
        ct_trans_mat(ct_path, NORIG, TORIG, "ras2ras", transform=p)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-golden-inputs":
        for path in write_golden_inputs(sys.argv[2]):
            print(path)
    else:
        print("usage: python tests/test_coregistration.py --write-golden-inputs DIR")
