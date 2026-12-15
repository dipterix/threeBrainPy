"""YAEL device groups: rigid fit from control points, contacts by ContactOrder, rotation, labels."""

import os

import numpy as np
import pandas as pd
import pytest

import threebrainpy
from threebrainpy.apps.yael import contacts as ct
from threebrainpy.apps.yael import devices
from threebrainpy.apps.yael.plan import PlanGroup, build_plan
from threebrainpy.core.prototypes import ElectrodePrototype

from conftest import NORIG

NAME = "DBS-MEDTRONIC-3387"
TORIG = np.array([[-1.0, 0, 0, 16], [0, 0, 1, -16], [0, -1, 0, 16], [0, 0, 0, 1]])


@pytest.fixture(scope="module")
def proto():
    # the shipped file, so a user prototype folder cannot change the test
    path = os.path.join(os.path.dirname(threebrainpy.__file__), "prototypes", NAME + ".json")
    return ElectrodePrototype.from_file(path)


def rigid():
    q, _ = np.linalg.qr(np.array([[0.3, -0.5, 0.8], [0.9, 0.2, -0.1], [0.1, 0.7, 0.4]]))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    m44 = np.eye(4)
    m44[:3, :3] = q
    m44[:3, 3] = [-12.0, -14.0, -4.0]
    return m44


def apply(m44, xyz):
    xyz = np.asarray(xyz, dtype=float)
    return (m44[:3, :3] @ xyz.T).T + m44[:3, 3]


def device_table(spec="4"):
    plan = build_plan([PlanGroup("LD", spec, NAME)], {NAME: 4})
    return ct.plan_table(plan, "SYN01")


def coords(table):
    return table.loc[ct.group_index(table, "LD"), ["Coord_x", "Coord_y", "Coord_z"]].to_numpy()


def test_prototype_fields(proto):
    assert proto.n_channels == 4
    assert devices.n_control_points(proto) == 4
    assert devices.control_point_orders(proto).tolist() == [1, 2, 3, 4]


def test_two_control_points_place_every_contact(proto):
    m44 = rigid()
    world = apply(m44, proto.model_control_points)
    points = devices.empty_points(proto)
    points[0], points[3] = world[0], world[3]
    table, fitted = devices.place_contacts(device_table(), "LD", proto, points)
    assert fitted is not None
    assert np.allclose(coords(table), apply(m44, proto.contact_center), atol=1e-6)
    assert set(table["Coord_x"] == table["OrigCoord_x"]) == {True}


def test_unplugged_slots_take_their_contact(proto):
    m44 = rigid()
    world = apply(m44, proto.model_control_points)
    points = devices.empty_points(proto)
    points[0], points[3] = world[0], world[3]
    table = device_table("NAx1,1-3")  # channels 1-3 are contacts 2-4
    table, _ = devices.place_contacts(table, "LD", proto, points)
    assert np.allclose(coords(table), apply(m44, proto.contact_center)[1:], atol=1e-6)


def test_one_control_point_places_only_that_contact(proto):
    table = device_table()
    table.loc[ct.group_index(table, "LD"), "FSLabel"] = "Stale"
    points = devices.empty_points(proto)
    points[0] = [1.0, 2.0, 3.0]
    table, fitted = devices.place_contacts(table, "LD", proto, points, hemisphere="left")
    assert fitted is None
    assert coords(table)[0].tolist() == [1.0, 2.0, 3.0]
    rest = table.loc[ct.group_index(table, "LD")[1:]]
    assert not ct.is_placed(table)[rest.index].any()
    assert set(rest["FSLabel"]) == {"Unknown"} and set(rest["Hemisphere"]) == {"left"}


def test_restore_points_from_a_saved_table(proto):
    m44 = rigid()
    table = device_table()
    index = ct.group_index(table, "LD")
    table.loc[index, ["Coord_x", "Coord_y", "Coord_z"]] = apply(m44, proto.contact_center)
    points, restored = devices.restore_points(table, "LD", proto)
    assert np.allclose(points, apply(m44, proto.model_control_points), atol=1e-6)
    assert np.allclose(apply(restored, proto.contact_center), apply(m44, proto.contact_center), atol=1e-6)


def test_points_from_viewer_use_localization_order(proto):
    viewer = pd.DataFrame({"Coord_x": [4.0, 1.0], "Coord_y": [5.0, 2.0], "Coord_z": [6.0, 3.0],
                           "LocalizationOrder": [2, 1]})
    points = devices.points_from_viewer(proto, viewer)
    assert points[:2].tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert np.isnan(points[2:]).all()


def test_rotate_matches_the_viewer_quaternion():
    # q = (d sin(a), cos(a)) rotates by 2a about d, as RAVE applies it
    m44 = np.eye(4)
    m44[:3, 3] = [1.0, 2.0, 3.0]
    rotated = devices.rotate(m44, [0, 0, 1], 0.3)
    c, s = np.cos(0.6), np.sin(0.6)
    assert np.allclose(rotated[:3, :3], [[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert np.allclose(rotated[:3, 3], [1.0, 2.0, 3.0])


def test_viewer_params(proto):
    m44 = rigid()
    params = devices.viewer_params(proto, m44)
    assert params["is_prototype"] is True and params["name"] == NAME
    assert np.allclose(params["transform"], m44.reshape(-1))
    assert devices.instance_name("SYN01", proto) == "SYN01, Prototype - " + NAME


def test_label_contacts_with_synthetic_atlases(proto, fs_subject):
    from threebrainpy.core.fslabels import load_fs_label_atlases
    table = device_table()
    index = ct.group_index(table, "LD")
    # x = -7 lies in Left-Thalamus (10) of the synthetic atlas, x = 5 in Right-Thalamus (49)
    table.loc[index, ["Coord_x", "Coord_y", "Coord_z"]] = [[-7, 0, 0], [-7, 1, 0], [5, 0, 0], [0, 0, 0]]
    atlases = load_fs_label_atlases(os.path.join(fs_subject, "mri"))
    labeled = devices.label_contacts(table, "LD", "auto", atlases, NORIG, TORIG)
    rows = labeled.loc[index]
    assert rows["FSIndex"].tolist()[:3] == [10, 10, 49]
    assert rows["Hemisphere"].tolist()[:3] == ["left", "left", "right"]
    assert rows["FSIndex_aparc_DKTatlas_aseg"].tolist()[0] == 10
    assert rows["FSLabel"].tolist()[3] == "Unknown"
