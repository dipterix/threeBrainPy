"""Brain: regression tests for the fixed issues, the viewer config, localize() and the engine."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from threebrainpy.core.colormap import ElectrodeColormap
from threebrainpy.core.keyframe import SimpleKeyframe
from threebrainpy.core.mat44 import Mat44

from conftest import NORIG, write_subject

nib = pytest.importorskip("nibabel")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORIG = np.array([[-1.0, 0, 0, 16], [0, 0, 1, -16], [0, -1, 0, 16], [0, 0, 0, 1]])


def exact_case_exists(path):
    """True when every component of `path` exists with exactly this letter case."""
    path = os.path.abspath(path)
    parts = []
    head = path
    while True:
        head, tail = os.path.split(head)
        if not tail:
            break
        parts.append((head, tail))
    return all(name in os.listdir(parent) for parent, name in reversed(parts))


def contacts_table():
    return pd.DataFrame({"Electrode": [1, 2], "Label": ["A1", "A2"],
                         "x": [1.0, 2.0], "y": [0.0, 0.0], "z": [0.0, 0.0]})


def test_synthetic_subject_transforms(brain):
    assert np.allclose(brain.vox2ras.mat, NORIG)
    assert np.allclose(brain.vox2ras_tkr.mat, TORIG)


# ---- issue 1: packaged colour tables are referenced with the folder's exact case
def test_global_lut_paths_have_exact_case(brain, tmp_path, monkeypatch):
    from threebrainpy.core import group as group_module
    seen = []
    original = group_module.GeomWrapper.set_group_data

    def spy(self, name, value, is_cache=False, absolute_path=None):
        if is_cache:
            seen.append(os.path.abspath(absolute_path or value))
        return original(self, name, value, is_cache=is_cache, absolute_path=absolute_path)

    monkeypatch.setattr(group_module.GeomWrapper, "set_group_data", spy)
    brain.build_data(path=str(tmp_path), skeleton=False)
    tables = [p for p in seen if os.path.basename(p) in
              ("ContinuousSample.json", "FreeSurferColorLUT.json", "FSColorLUT.json")]
    assert len(tables) == 3
    for path in tables:
        assert exact_case_exists(path), path


# ---- issue 2: Mat44 honours byrow=False for 16 values
def test_mat44_column_major_16_values():
    values = list(range(16))
    assert np.array_equal(Mat44(values, byrow=True).mat, np.arange(16.0).reshape(4, 4))
    assert np.array_equal(Mat44(values, byrow=False).mat, np.arange(16.0).reshape(4, 4).T)


# ---- issue 3: the continuous value range accumulates min and max
def test_colormap_continuous_range_accumulates():
    cmap = ElectrodeColormap("power", "continuous")
    cmap.symmetrical = False
    cmap.update_from_keyframe(SimpleKeyframe("power", [1.0, 5.0], time=[0.0, 1.0]))
    cmap.update_from_keyframe(SimpleKeyframe("power", [-2.0, 3.0], time=[0.0, 1.0]))
    assert list(cmap.value_range) == [-2.0, 5.0]


# ---- issue 4: clean_electrodes() removes contacts and their colour maps
def test_clean_electrodes(brain):
    assert brain.add_electrodes(contacts_table()) == 2
    brain.set_electrode_values(pd.DataFrame({"Electrode": [1, 2], "power": [0.5, 1.5]}))
    assert brain._electrode_cmaps
    brain.clean_electrodes()
    assert brain.electrode_contacts == {}
    assert brain.get_electrode_contact(1) is None
    assert brain._electrode_cmaps == {}
    assert brain.add_electrodes(contacts_table().iloc[:1]) == 1


# ---- issue 5: ElectrodeColormap.update_from_electrodes imports the right module
def test_colormap_update_from_electrodes(brain):
    brain.add_electrodes(contacts_table())
    brain.set_electrode_values(pd.DataFrame({"Electrode": [1, 2], "power": [0.5, 1.5]}))
    cmap = ElectrodeColormap("power", "continuous")
    keyframes = list(cmap.update_from_electrodes(*brain.electrode_contacts.values()))
    assert len(keyframes) == 2


# ---- issue 6: a volume on another grid is placed with the subject's transform
def test_volume_on_other_grid_uses_subject_transform(tmp_path):
    from threebrainpy.core import Brain
    root = write_subject(str(tmp_path / "subject"))
    other = np.diag([2.0, 2.0, 2.0, 1.0])
    other[:3, 3] = [-20.0, -30.0, -10.0]
    data = np.zeros((16, 16, 16), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, other), os.path.join(root, "mri", "other.nii.gz"))
    brain = Brain("SYN02", root)
    cube = brain.add_volume("other", is_continuous=True)
    expected = TORIG @ np.linalg.inv(NORIG)
    assert np.allclose(np.asarray(cube.to_dict()["trans_mat"], dtype=float).reshape(4, 4), expected)


# ---- issue 8: atlas names keep their letter case (the viewer looks them up by exact name)
def test_atlas_names_keep_case(brain):
    cube = brain.add_volume("aparc.DKTatlas+aseg", is_continuous=False)
    assert cube.name == "Atlas - aparc_DKTatlas_aseg (SYN01)"
    assert "aparc_DKTatlas_aseg" in brain._volumes


# ---- viewer config ---------------------------------------------------------
def test_build_config_and_settings(brain, tmp_path):
    brain.localize()
    brain.add_electrodes(contacts_table())
    payload = brain.build_data(path=str(tmp_path), skeleton=False, title="Test")
    settings = payload["settings"]
    assert settings["worker_script"] == "lib/three-brain-1.0.0/threebrain-worker.js"
    assert settings["title"] == "Test"
    assert settings["enable_cache"] is False
    assert isinstance(settings["default_controllers"], dict)
    assert settings["default_controllers"]["Edit Mode"] == "MRI slice"
    assert settings["control_presets"][0] == "localization"
    with open(os.path.join(tmp_path, "lib", "threebrain_data-0", payload["data_filename"])) as f:
        config = json.load(f)
    names = {g["name"] for g in config["geoms"]}
    for atlas in ("aparc_aseg", "aparc_DKTatlas_aseg", "aparc_a2009s_aseg", "aseg"):
        assert "Atlas - {} (SYN01)".format(atlas) in names
    spheres = [g for g in config["geoms"] if g.get("subtype") == "SphereGeometry"]
    assert len(spheres) == 2
    for key in ("prototype_name", "fixed_color", "surface_offset", "additional_info"):
        assert key in spheres[0]
    assert any(g["name"].startswith("T1 (SYN01)") for g in config["geoms"])


def test_add_ct_and_localize_with_ct(brain, tmp_path):
    data = np.zeros((32, 32, 32), dtype=np.float32)
    data[10:12, 10:12, 10:12] = 3500
    ct_path = str(tmp_path / "ct.nii.gz")
    nib.save(nib.Nifti1Image(data, NORIG), ct_path)
    brain.localize(ct=ct_path)
    cube = brain._volumes["CT"]
    info = cube.to_dict()
    assert info["name"] == "Atlas - CT (SYN01)"
    assert np.allclose(np.asarray(info["trans_mat"], dtype=float).reshape(4, 4), TORIG @ np.linalg.inv(NORIG))
    assert info["color_map"]["mapDataType"] == "continuous"
    controllers = brain.viewer_settings()["default_controllers"]
    assert controllers["Edit Mode"] == "CT/volume"
    assert controllers["Voxel Type"] == "CT"


# ---- vendored engine -----------------------------------------------------------
def test_vendored_engine_matches_checksums():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import sync_engine
    finally:
        sys.path.pop(0)
    from threebrainpy.templates import ENGINE_VERSION, engine_info
    target = os.path.join(ROOT, "threebrainpy", "templates", "lib", "three-brain-1.0.0")
    assert sync_engine.check_engine(target) == []
    assert ENGINE_VERSION == engine_info()["version"]
