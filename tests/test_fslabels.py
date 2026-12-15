"""Tests for threebrainpy.core.fslabels (port of RAVE's compute_fs_labels).

Synthetic 24^3 label volumes. With `V2R` (1 mm, origin -12), a tkrRAS point
(x, y, z) falls in voxel (x + 12, y + 12, z + 12); P = (1, 2, 3) is voxel
(13, 14, 15) and its +-2 mm search box is [11, 15] x [12, 16] x [13, 17].
"""

import numpy as np
import nibabel as nib
import pytest

from threebrainpy.core.fslabels import (
    FS_LABEL_PICK_ORDER, FsLabelAtlas, compute_fs_labels, load_fs_label_atlases,
    load_fs_lut,
)

FAKE_LUT = {
    0: "Unknown",
    2: "Left-Cerebral-White-Matter",
    16: "Brain-Stem",
    41: "Right-Cerebral-White-Matter",
    1001: "ctx-lh-bankssts",
    1002: "ctx-lh-caudalanteriorcingulate",
    2001: "ctx-rh-bankssts",
    2002: "ctx-rh-caudalanteriorcingulate",
    11101: "ctx_lh_G_and_S_frontomargin",
    12101: "ctx_rh_G_and_S_frontomargin",
}

SHAPE = (24, 24, 24)
V2R = np.array([[1.0, 0, 0, -12], [0, 1.0, 0, -12], [0, 0, 1.0, -12], [0, 0, 0, 1]])
P = (1.0, 2.0, 3.0)
C = (13, 14, 15)

COLUMNS = ["Hemisphere", "FSIndex", "FSLabel",
           "FSIndex_aparc_a2009s_aseg", "FSLabel_aparc_a2009s_aseg",
           "FSIndex_aparc_aseg", "FSLabel_aparc_aseg",
           "FSIndex_aparc_DKTatlas_aseg", "FSLabel_aparc_DKTatlas_aseg",
           "FSIndex_aseg", "FSLabel_aseg"]


def _atlas(voxels=(), fill=0, vox2ras=V2R, shape=SHAPE):
    data = np.full(shape, fill, dtype=np.int32)
    for ijk, value in voxels:
        data[tuple(ijk)] = value
    return FsLabelAtlas(data, vox2ras)


def _off(di, dj, dk):
    return (C[0] + di, C[1] + dj, C[2] + dk)


def _labels(points, hemisphere, **atlases):
    names = {"aseg": "aseg", "aparc_aseg": "aparc+aseg",
             "dkt": "aparc.DKTatlas+aseg", "a2009s": "aparc.a2009s+aseg"}
    return compute_fs_labels(points, hemisphere=hemisphere, lut=FAKE_LUT,
                             atlases=dict((names[k], v) for k, v in atlases.items()))


def test_shipped_lut():
    lut = load_fs_lut()
    assert lut.label(1001) == "ctx-lh-bankssts"
    assert lut.index("ctx-rh-bankssts") == 2001
    assert lut.label(0) == "Unknown"
    assert lut.label(987654) == "Unknown"
    assert lut.ids == sorted(lut.ids)


def test_direct_hit_and_columns():
    df = _labels([P], "left", aparc_aseg=_atlas([(C, 1001)]))
    assert list(df.columns) == COLUMNS
    row = df.iloc[0]
    assert row["FSIndex_aparc_aseg"] == 1001
    assert row["FSLabel_aparc_aseg"] == "ctx-lh-bankssts"
    # a2009s is missing, so FSLabel comes from aparc+aseg
    assert row["FSIndex"] == 1001 and row["FSLabel"] == "ctx-lh-bankssts"
    assert row["FSIndex_aseg"] == 0 and row["FSLabel_aseg"] == "Unknown"
    assert row["Hemisphere"] == "left"


def test_box_vote_prefers_cortex_and_ignores_outside():
    voxels = [(_off(0, 0, 0), 2)]  # white matter at the point: not preferred
    voxels += [(_off(-2, 0, 0), 1001), (_off(2, 2, 2), 1001), (_off(0, -2, 1), 1001)]
    voxels += [(_off(1, 1, 1), 1002), (_off(-1, -1, -1), 1002)]
    # just outside the +-2 voxel box: not counted
    voxels += [(_off(-3, 0, 0), 1002), (_off(3, 0, 0), 1002), (_off(0, 3, 0), 1002),
               (_off(0, 0, -3), 1002)]
    atlas = _atlas(voxels)
    # white matter (2) fills the rest of the box but is not preferred
    box = atlas.data[C[0] - 2:C[0] + 3, C[1] - 2:C[1] + 3, C[2] - 2:C[2] + 3]
    box[box == 0] = 2
    df = _labels([P], "left", aparc_aseg=atlas)
    assert df["FSIndex_aparc_aseg"][0] == 1001
    # aseg has no preferred ranges: a direct hit on white matter is kept
    df = _labels([P], "left", aseg=atlas)
    assert df["FSIndex_aseg"][0] == 2
    assert df["FSIndex"][0] == 2 and df["FSLabel"][0] == "Left-Cerebral-White-Matter"


def test_tie_goes_to_larger_index():
    voxels = [(_off(1, 0, 0), 1001), (_off(0, 1, 0), 1001),
              (_off(-1, 0, 0), 1002), (_off(0, -1, 0), 1002)]
    df = _labels([P], "left", aparc_aseg=_atlas(voxels))
    assert df["FSIndex_aparc_aseg"][0] == 1002
    voxels.append((_off(0, 0, 1), 1001))
    df = _labels([P], "left", aparc_aseg=_atlas(voxels))
    assert df["FSIndex_aparc_aseg"][0] == 1001


def test_hemisphere_swap():
    # left contact, only right-hemisphere labels nearby -> their left counterparts
    aparc = _atlas([(_off(0, 0, 0), 2001), (_off(1, 0, 0), 2001), (_off(0, 1, 0), 2002)])
    aseg = _atlas([(_off(0, 0, 1), 41)])
    a2009s = _atlas([(_off(-1, 0, 0), 12101)])
    df = _labels([P], "left", aparc_aseg=aparc, aseg=aseg, a2009s=a2009s)
    row = df.iloc[0]
    assert row["FSIndex_aparc_aseg"] == 1001
    assert row["FSLabel_aparc_aseg"] == "ctx-lh-bankssts"
    assert row["FSIndex_aseg"] == 2
    assert row["FSLabel_aseg"] == "Left-Cerebral-White-Matter"
    assert row["FSIndex_aparc_a2009s_aseg"] == 11101
    # a2009s comes first in the pick order
    assert row["FSIndex"] == 11101 and row["FSLabel"] == "ctx_lh_G_and_S_frontomargin"
    # right contact: a right label at the point is a direct hit, no swap
    df = _labels([P], "right", aparc_aseg=aparc)
    assert df["FSIndex_aparc_aseg"][0] == 2001
    # a left label at the point is skipped for a right contact; the box has
    # both, and the right one wins even with fewer voxels
    aparc = _atlas([(_off(0, 0, 0), 1001), (_off(1, 0, 0), 1001), (_off(0, 1, 0), 2002)])
    df = _labels([P], "right", aparc_aseg=aparc)
    assert df["FSIndex_aparc_aseg"][0] == 2002


def test_auto_hemisphere_from_labels():
    # first pass ("auto"): aparc+aseg gives 1001 (3 voxels vs 2); aseg says
    # "Right-..." and comes first, so the contact is right and is relabeled
    aparc = _atlas([(_off(1, 0, 0), 1001), (_off(0, 1, 0), 1001), (_off(0, 0, 1), 1001),
                    (_off(-1, 0, 0), 2001), (_off(0, -1, 0), 2001)])
    aseg = _atlas([(_off(0, 0, 0), 41)])
    df = _labels([P], "auto", aparc_aseg=aparc, aseg=aseg)
    assert df["Hemisphere"][0] == "right"
    assert df["FSIndex_aparc_aseg"][0] == 2001
    assert df["FSIndex_aseg"][0] == 41
    # without aseg, the first pass label (1001, "ctx-lh-") decides
    df = _labels([P], "auto", aparc_aseg=aparc)
    assert df["Hemisphere"][0] == "left"
    assert df["FSIndex_aparc_aseg"][0] == 1001
    # aseg label without a side ("Brain-Stem") is skipped for the inference
    df = _labels([P], "AUTO", aparc_aseg=aparc, aseg=_atlas([(_off(0, 0, 0), 16)]))
    assert df["Hemisphere"][0] == "left"


def test_auto_hemisphere_from_x_sign_and_recycling():
    empty = _atlas()
    pts = [(-3.0, 2.0, 3.0), (3.0, 2.0, 3.0), (5.0, 2.0, 3.0)]
    df = _labels(pts, ["auto", None], aparc_aseg=empty)
    assert list(df["Hemisphere"]) == ["left", "right", "right"]
    assert list(df["FSIndex"]) == [0, 0, 0]
    assert list(df["FSLabel"]) == ["Unknown"] * 3
    # recycled hemisphere vector
    df = _labels(pts, ["Left", "right"], aparc_aseg=empty)
    assert list(df["Hemisphere"]) == ["left", "right", "left"]


def test_not_localized_origin():
    # a label sits at tkrRAS (0, 0, 0) but the origin means "not localized"
    atlas = _atlas([((12, 12, 12), 1001)])
    df = _labels([(0.0, 0.0, 0.0), (np.nan, 1.0, 2.0), P], "auto",
                 aparc_aseg=atlas, aseg=atlas)
    for ii in (0, 1):
        row = df.iloc[ii]
        assert row["Hemisphere"] == "auto"
        assert row["FSIndex"] == 0 and row["FSLabel"] == "Unknown"
        for name in ("aparc_a2009s_aseg", "aparc_aseg", "aparc_DKTatlas_aseg", "aseg"):
            assert row["FSIndex_" + name] == 0
            assert row["FSLabel_" + name] == "Unknown"
    assert df["Hemisphere"][2] == "right"  # x > 0, no labels near P


def test_pick_order():
    near = _atlas([(_off(0, 0, 0), 1002)])
    wm = _atlas([(_off(0, 0, 0), 2)])
    empty = _atlas()
    df = _labels([P], "left", a2009s=empty, aparc_aseg=empty, dkt=near, aseg=wm)
    assert df["FSIndex"][0] == 1002
    assert df["FSLabel"][0] == "ctx-lh-caudalanteriorcingulate"
    df = _labels([P], "left", a2009s=empty, aparc_aseg=empty, dkt=empty, aseg=wm)
    assert df["FSIndex"][0] == 2
    df = _labels([P], "left", a2009s=empty, aparc_aseg=near, dkt=near, aseg=wm)
    assert df["FSIndex"][0] == 1002 and df["FSIndex_aparc_DKTatlas_aseg"][0] == 1002


def test_box_with_fractional_step():
    # 0.8 mm voxels: 2 mm = 2.5 voxels; the box around index 13 is
    # round(10.5) = 11 .. round(15.5) = 16 (floor(x + 0.5), as in JS)
    v2r = np.diag([0.8, 0.8, 0.8, 1.0])
    v2r[:3, 3] = -0.8 * 12
    atlas = _atlas([(_off(3, 0, 0), 1001), (_off(-3, 0, 0), 1002),
                    (_off(-3, 1, 0), 1002)], vox2ras=v2r)
    p = tuple(0.8 * np.array([1.0, 2.0, 3.0]))
    df = _labels([p], "left", aparc_aseg=atlas)
    assert df["FSIndex_aparc_aseg"][0] == 1001


def test_box_clamped_at_border():
    # voxel x = 0 (and x = -3, outside): the box is moved inside to x in [0, 4]
    atlas = _atlas([((4, C[1], C[2]), 1001), ((5, C[1], C[2]), 1002),
                    ((5, C[1] + 1, C[2]), 1002)])
    df = _labels([(-12.0, 2.0, 3.0), (-15.0, 2.0, 3.0)], "left", aparc_aseg=atlas)
    assert list(df["FSIndex_aparc_aseg"]) == [1001, 1001]


def test_load_from_mri_dir_and_scanner_route(tmp_path):
    # LIA conformed-like grid, c_ras = (3, -4, 5)
    norig = np.array([[-1.0, 0, 0, 15], [0, 0, 1, -16], [0, -1, 0, 17], [0, 0, 0, 1]])
    torig = np.array([[-1.0, 0, 0, 12], [0, 0, 1, -12], [0, -1, 0, 12], [0, 0, 0, 1]])
    data = np.zeros(SHAPE, dtype=np.int32)
    data[C] = 2001
    data[_off(1, 0, 0)] = 1002
    nib.save(nib.MGHImage(data, norig), str(tmp_path / "aparc+aseg.mgz"))
    aseg = np.zeros(SHAPE, dtype=np.int16)
    aseg[C] = 41
    nib.save(nib.Nifti1Image(aseg, norig), str(tmp_path / "aseg.nii.gz"))
    atlases = load_fs_label_atlases(str(tmp_path))
    assert sorted(atlases) == ["aparc+aseg", "aseg"]  # missing atlases skipped
    np.testing.assert_allclose(atlases["aparc+aseg"].vox2ras_tkr, torig)

    tkr = torig.dot(np.array(list(C) + [1.0]))[:3]
    want = {"FSIndex": 2001, "FSIndex_aparc_aseg": 2001, "FSIndex_aseg": 41,
            "FSIndex_aparc_a2009s_aseg": 0, "FSIndex_aparc_DKTatlas_aseg": 0,
            "Hemisphere": "right"}
    by_dir = compute_fs_labels([tkr], "auto", mri_dir=str(tmp_path), lut=FAKE_LUT)
    preloaded = compute_fs_labels([tkr], "auto", atlases=atlases, lut=FAKE_LUT,
                                  norig=norig, torig=torig)
    for df in (by_dir, preloaded):
        for key, value in want.items():
            assert df[key][0] == value, key
    # left: the rh label at the point is skipped; 1002 is the only lh label
    df = compute_fs_labels([tkr], "left", atlases=atlases, lut=FAKE_LUT)
    assert df["FSIndex_aparc_aseg"][0] == 1002
    with pytest.raises(ValueError, match="norig"):
        compute_fs_labels([tkr], "left", atlases=atlases, lut=FAKE_LUT, norig=norig)


def test_empty_and_no_atlases():
    df = compute_fs_labels(np.zeros((0, 3)), lut=FAKE_LUT)
    assert list(df.columns) == COLUMNS and len(df) == 0
    df = compute_fs_labels([P], "left", lut=FAKE_LUT)
    assert df["FSIndex"][0] == 0 and df["FSLabel"][0] == "Unknown"
    assert set(FS_LABEL_PICK_ORDER) == {
        "aparc.a2009s+aseg", "aparc+aseg", "aparc.DKTatlas+aseg", "aseg"}
