"""YAEL coregistration pipelines: which files each needs and the localize() arguments."""

import os

import pytest

from threebrainpy.apps.yael import pipelines


@pytest.fixture()
def files(tmp_path):
    names = ["CT_RAW.nii.gz", "CT_IJK_to_MR_RAS.txt", "CT_RAS_to_MR_RAS.txt", "ct2t1.mat", "MRI.nii.gz",
             "ANTs_0GenericAffine.mat"]
    for name in names:
        (tmp_path / name).write_text("x")
    return {name: str(tmp_path / name) for name in names}


@pytest.mark.parametrize("name, space", [
    (None, "resampled"),
    ("CT_IJK_to_MR_RAS.txt", "ijk2ras"),
    ("/a/CT_RAS_to_MR_RAS.txt", "ras2ras"),
    ("ct2t1.mat", "fsl"),
    ("ANTs_0GenericAffine.mat", "ants"),
])
def test_infer_rave_space(name, space):
    assert pipelines.infer_rave_space(name) == space


def test_no_ct():
    result = pipelines.resolve_inputs("none")
    assert result["ct"] is None and result["errors"] == []


def test_rave_with_transform(files):
    result = pipelines.resolve_inputs("rave", ct=files["CT_RAW.nii.gz"], transform=files["CT_IJK_to_MR_RAS.txt"])
    assert result["errors"] == []
    assert (result["space"], result["transform"], result["mri"]) == ("ijk2ras", files["CT_IJK_to_MR_RAS.txt"], None)


def test_rave_resampled_ct_needs_no_transform(files):
    result = pipelines.resolve_inputs("rave", ct=files["CT_RAW.nii.gz"])
    assert result["errors"] == [] and result["space"] == "resampled" and result["transform"] is None


def test_rave_fsl_matrix_needs_the_reference_mri(files):
    result = pipelines.resolve_inputs("rave", ct=files["CT_RAW.nii.gz"], transform=files["ct2t1.mat"])
    assert result["space"] == "fsl"
    assert any("flirt reference" in e for e in result["errors"])
    result = pipelines.resolve_inputs("rave", ct=files["CT_RAW.nii.gz"], transform=files["ct2t1.mat"],
                                      mri=files["MRI.nii.gz"])
    assert result["errors"] == [] and result["mri"] == files["MRI.nii.gz"]


def test_rave_space_override(files):
    result = pipelines.resolve_inputs("rave", ct=files["CT_RAW.nii.gz"], transform=files["CT_IJK_to_MR_RAS.txt"],
                                      space="ras2ras")
    assert result["space"] == "ras2ras"


def test_ants_fixed_ct_inverts(files):
    result = pipelines.resolve_inputs("ants", ct=files["CT_RAW.nii.gz"], transform=files["ANTs_0GenericAffine.mat"],
                                      ct_is_fixed=True)
    assert result["errors"] == [] and result["space"] == "ants" and result["invert"] is True


@pytest.mark.parametrize("pipeline", ["spm", "ielvis"])
def test_resampled_pipelines(files, pipeline):
    result = pipelines.resolve_inputs(pipeline, ct=files["CT_RAW.nii.gz"], transform=files["ct2t1.mat"])
    assert result["errors"] == [] and result["space"] == "resampled" and result["transform"] is None


def test_errors(files, tmp_path):
    assert pipelines.resolve_inputs("unknown")["errors"]
    result = pipelines.resolve_inputs("fsl", ct=str(tmp_path / "missing.nii"))
    messages = " ".join(result["errors"])
    assert "CT file not found" in messages and "transform" in messages and "-ref" in messages


def test_visible_fields():
    assert pipelines.visible_fields("rave", "ijk2ras") == ["ct", "transform"]
    assert pipelines.visible_fields("rave", "fsl") == ["ct", "transform", "mri"]
    assert pipelines.visible_fields("none") == []


def test_freesurfer_folder_checks(fs_subject, tmp_path):
    assert pipelines.check_freesurfer_dir(fs_subject) == []
    assert pipelines.check_freesurfer_dir("") == ["Choose the FreeSurfer subject folder."]
    empty = tmp_path / "empty"
    (empty / "mri").mkdir(parents=True)
    problems = pipelines.check_freesurfer_dir(str(empty))
    assert any("no T1 image" in p for p in problems) and any("surf/" in p for p in problems)
    assert "surf/lh.pial-outer-smoothed" in pipelines.missing_optional_files(fs_subject)


def test_default_output_dir():
    assert pipelines.default_output_dir("/data/sub01/fs/") == os.path.join("/data/sub01", "electrode_localization")
    assert pipelines.default_output_dir("") == ""
