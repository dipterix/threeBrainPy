"""YAEL contact table: viewer mapping, merge on plan changes, derived columns, CSV."""

import numpy as np
import pandas as pd
import pytest

from threebrainpy.apps.yael import contacts as ct
from threebrainpy.apps.yael.plan import PlanGroup, build_plan


def make_table():
    plan = build_plan([PlanGroup("LA", "8"), PlanGroup("G", "4", "ECoG")])
    return ct.plan_table(plan, "SYN01")


def viewer(points, orders=None, labels=None):
    """A viewer localization table: one row per point (tkrRAS)."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(points)
    return pd.DataFrame({
        "Coord_x": points[:, 0], "Coord_y": points[:, 1], "Coord_z": points[:, 2],
        "OrigCoord_x": points[:, 0], "OrigCoord_y": points[:, 1], "OrigCoord_z": points[:, 2],
        "LocalizationOrder": orders if orders is not None else list(range(1, n + 1)),
        "Label": labels if labels is not None else ["NoLabel{}".format(k) for k in range(n)],
        "FSIndex": [10] * n, "FSLabel": ["Left-Thalamus"] * n, "Hemisphere": ["left"] * n,
        "SurfaceElectrode": [False] * n, "VertexNumber": [-1] * n,
    })


def coords(table, label):
    rows = table.loc[ct.group_index(table, label)]
    return rows[["Coord_x", "Coord_y", "Coord_z"]].to_numpy()


def test_plan_table_defaults():
    table = make_table()
    assert list(table.columns[:len(ct.FINAL_COLUMNS)]) == ct.FINAL_COLUMNS
    assert list(table["Label"]) == ["LA{}".format(k) for k in range(1, 9)] + ["G1", "G2", "G3", "G4"]
    assert list(table["Radius"]) == [1.0] * 8 + [2.0] * 4
    assert list(table["SurfaceElectrode"]) == [False] * 8 + [True] * 4
    assert not ct.is_placed(table).any()
    assert ct.group_progress(table) == {"LA": (0, 8), "G": (0, 4)}


def test_clicks_fill_the_next_channels_and_the_mapping_persists():
    table = make_table()
    table, mapping, extra = ct.apply_viewer_table(table, "LA", viewer([[1, 2, 3], [4, 5, 6]]), [])
    assert extra == 0
    assert coords(table, "LA")[:2].tolist() == [[1, 2, 3], [4, 5, 6]]
    # the viewer reports again with a third point: rows 1, 2 stay, row 3 is new
    table, mapping, _ = ct.apply_viewer_table(table, "LA", viewer([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), mapping)
    assert coords(table, "LA")[:3].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert ct.group_progress(table)["LA"] == (3, 8)
    assert table.loc[ct.group_index(table, "LA")[0], "FSLabel"] == "Left-Thalamus"


def test_interpolate_keeps_shaft_order():
    table = make_table()
    first, last = np.array([-25.0, 0, 0]), np.array([-53.0, 0, 0])
    table, mapping, _ = ct.apply_viewer_table(table, "LA", viewer([first, last]), [])
    # Interpolate: the viewer replaces its last contact by 7 contacts ending at `last`
    line = [first + (last - first) * k / 7 for k in range(8)]
    table, mapping, extra = ct.apply_viewer_table(table, "LA", viewer(line), mapping, interpolation="6")
    assert extra == 0
    assert np.allclose(coords(table, "LA"), line)
    assert set(table.loc[ct.group_index(table, "LA"), "Interpolation"]) == {"6"}


def test_resent_contacts_with_a_gap_and_next_click():
    table = make_table()
    index = ct.group_index(table, "LA")
    table, _, _ = ct.apply_viewer_table(table, "LA", viewer([[1, 1, 1], [9, 9, 9]]), [index[0], index[2]])
    # LA1 and LA3 are placed; a new viewer point (order 3) goes to LA2, the first free channel
    table, mapping, _ = ct.apply_viewer_table(
        table, "LA", viewer([[1, 1, 1], [9, 9, 9], [5, 5, 5]]), [index[0], index[2]])
    assert mapping == [index[0], index[2], index[1]]
    assert coords(table, "LA")[:3].tolist() == [[1, 1, 1], [5, 5, 5], [9, 9, 9]]


def test_points_the_viewer_no_longer_reports_are_cleared():
    table = make_table()
    table, mapping, _ = ct.apply_viewer_table(table, "LA", viewer([[1, 1, 1], [2, 2, 2], [3, 3, 3]]), [])
    # contact 2 was removed in the viewer; the others keep their orders
    table, mapping, _ = ct.apply_viewer_table(
        table, "LA", viewer([[1, 1, 1], [3, 3, 3]], orders=[1, 3]), mapping, plan_hemisphere="auto")
    placed = ct.is_placed(table)
    index = ct.group_index(table, "LA")
    assert [bool(placed[i]) for i in index[:3]] == [True, False, True]
    assert table.at[index[1], "FSLabel"] == "Unknown"
    assert table.at[index[1], "Hemisphere"] == "auto"


def test_extra_points_are_counted():
    table = make_table()
    _, mapping, extra = ct.apply_viewer_table(table, "G", viewer(np.arange(15).reshape(5, 3) + 1), [])
    assert len(mapping) == 4
    assert extra == 1


def test_viewer_params_prefer_the_original_position():
    table = make_table()
    table, _, _ = ct.apply_viewer_table(table, "G", viewer([[1, 2, 3]]), [])
    index = ct.group_index(table, "G")[0]
    table.loc[index, ["Coord_x", "Coord_y", "Coord_z"]] = [1.5, 2.5, 3.5]  # after brain shift
    params = ct.viewer_params(table.loc[index])
    assert (params["Coord_x"], params["Coord_y"], params["Coord_z"]) == (1.0, 2.0, 3.0)
    assert params["Label"] == "G1"


def test_merge_existing_keeps_matching_contacts_and_lists_dropped_ones():
    old = make_table()
    old, _, _ = ct.apply_viewer_table(old, "LA", viewer([[1, 1, 1], [2, 2, 2]]), [])
    old, _, _ = ct.apply_viewer_table(old, "G", viewer([[3, 3, 3]]), [])
    # new plan: LA keeps channels 1-8; channel 9 (G1) now belongs to a depth group
    plan = build_plan([PlanGroup("LA", "8"), PlanGroup("H", "9-12")])
    merged, notes = ct.merge_existing(ct.plan_table(plan, "SYN01"), old)
    assert coords(merged, "LA")[:2].tolist() == [[1, 1, 1], [2, 2, 2]]
    assert not ct.is_placed(merged)[ct.group_index(merged, "H")].any()
    assert len(notes) == 1 and "G1 (channel 9)" in notes[0]


def test_derive_columns_follow_rave_formulas():
    norig = np.array([[-1.0, 0, 0, 20.5], [0, 0, 1, -14.0], [0, -1, 0, 18.0], [0, 0, 0, 1]])
    torig = np.array([[-1.0, 0, 0, 16], [0, 0, 1, -16], [0, -1, 0, 16], [0, 0, 0, 1]])
    xfm = np.array([[1.1, 0, 0, 1], [0, 1.05, 0, -2], [0, 0, 0.95, 3], [0, 0, 0, 1]])
    m152 = np.eye(4)
    m152[:3, 3] = [0.5, -0.5, 1.0]
    table = make_table()
    table, _, _ = ct.apply_viewer_table(table, "LA", viewer([[-7.0, 2.0, 3.0]]), [])
    derived = ct.derive_columns(table, norig, torig, xfm, m152)
    row = derived.loc[ct.group_index(derived, "LA")[0]]
    t1 = norig @ np.linalg.inv(torig) @ [-7.0, 2.0, 3.0, 1.0]
    assert np.allclose([row.T1R, row.T1A, row.T1S], t1[:3])
    assert np.allclose([row.MNI305_x, row.MNI305_y, row.MNI305_z], (xfm @ t1)[:3])
    assert np.allclose([row.MNI152_x, row.MNI152_y, row.MNI152_z], (m152 @ xfm @ t1)[:3])
    assert [row.MRVoxel_I, row.MRVoxel_J, row.MRVoxel_K] == [23, 13, 18]
    unplaced = derived.loc[ct.group_index(derived, "LA")[1]]
    assert [unplaced.T1R, unplaced.MNI152_x, unplaced.MRVoxel_I] == [0, 0, 0]


def test_final_table_and_csv_round_trip(tmp_path):
    table = make_table()
    table, _, _ = ct.apply_viewer_table(table, "G", viewer([[3, 3, 3]]), [])
    final = ct.final_table(table)
    assert list(final.columns) == ct.FINAL_COLUMNS
    assert set(final["SurfaceElectrode"]) == {"TRUE"} | ({"FALSE"} if (~table["SurfaceElectrode"]).any() else set())
    path = str(tmp_path / "electrodes.csv")
    ct.write_csv(final, path)
    again = ct.read_table(path)
    assert again["MRVoxel_I"].dtype.kind == "i" and again["FSIndex"].dtype.kind == "i"
    assert again["SurfaceElectrode"].tolist() == table["SurfaceElectrode"].tolist()
    assert np.allclose(coords(again, "G"), coords(table, "G"))


def test_backup_file(tmp_path):
    path = tmp_path / "electrodes_unsaved.csv"
    assert ct.backup_file(str(path)) is None
    path.write_text("a\n1\n")
    backup = ct.backup_file(str(path))
    assert backup and open(backup).read() == "a\n1\n"
