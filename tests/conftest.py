"""Shared fixtures: a tiny synthetic FreeSurfer subject (no real data needed)."""

import os

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

# A 32^3, 1 mm grid in LIA order (as FreeSurfer conforms) whose scanner RAS is
# offset from tkrRAS, so Norig and Torig differ.
NORIG = np.array([
    [-1.0, 0.0, 0.0, 20.5],
    [0.0, 0.0, 1.0, -14.0],
    [0.0, -1.0, 0.0, 18.0],
    [0.0, 0.0, 0.0, 1.0],
])
ATLASES = ("aparc+aseg", "aparc.DKTatlas+aseg", "aparc.a2009s+aseg", "aseg")
XFM = np.array([
    [1.1, 0.0, 0.0, 1.0],
    [0.0, 1.05, 0.0, -2.0],
    [0.0, 0.0, 0.95, 3.0],
])


def write_subject(root):
    """Write a minimal FreeSurfer-like subject under `root`; returns `root`."""
    mri = os.path.join(root, "mri")
    surf = os.path.join(root, "surf")
    os.makedirs(os.path.join(mri, "transforms"), exist_ok=True)
    os.makedirs(surf, exist_ok=True)
    t1 = np.zeros((32, 32, 32), dtype=np.uint8)
    t1[6:26, 6:26, 6:26] = 100
    nib.save(nib.MGHImage(t1, NORIG), os.path.join(mri, "T1.mgz"))
    # labels: left half (scanner x < 0 -> large voxel i) Left-Thalamus 10,
    # right half Right-Thalamus 49
    labels = np.zeros((32, 32, 32), dtype=np.int32)
    labels[6:26, 6:26, 6:26] = 49
    labels[21:26, 6:26, 6:26] = 10
    for name in ATLASES:
        nib.save(nib.MGHImage(labels, NORIG), os.path.join(mri, name + ".mgz"))
    with open(os.path.join(mri, "transforms", "talairach.xfm"), "w") as f:
        f.write("MNI Transform File\n\nTransform_Type = Linear;\nLinear_Transform =\n")
        for k, row in enumerate(XFM):
            f.write(" ".join("{:.6f}".format(v) for v in row) + (";\n" if k == 2 else "\n"))
    vertices = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    for hemi, shift in (("lh", -12.0), ("rh", 2.0)):
        nib.freesurfer.write_geometry(os.path.join(surf, hemi + ".pial"), vertices + [shift, 0, 0], faces)
    return root


@pytest.fixture(scope="session")
def fs_subject(tmp_path_factory):
    """Path to a synthetic FreeSurfer subject folder (`mri/`, `surf/`)."""
    return write_subject(str(tmp_path_factory.mktemp("fs_subject")))


@pytest.fixture()
def brain(fs_subject):
    from threebrainpy.core import Brain
    return Brain("SYN01", fs_subject)
