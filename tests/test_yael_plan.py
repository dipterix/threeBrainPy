"""YAEL electrode plan: channel syntax (RAVE rules), validation, CSV."""

import io

import pandas as pd
import pytest

from threebrainpy.apps.yael.plan import (PlanError, PlanGroup, build_plan, default_radius, explicit_spec,
                                         format_channels, parse_channel_list, plan_from_contacts, plan_to_csv,
                                         read_plan_csv)


@pytest.mark.parametrize("text, expected", [
    ("1-6,8", [1, 2, 3, 4, 5, 6, 8]),
    ("6-1", [6, 5, 4, 3, 2, 1]),
    ("1:3", [1, 2, 3]),
    ("NAx2,1-3", [None, None, 1, 2, 3]),
    ("5,", [5]),
    ("x,2", [2]),
])
def test_parse_channel_list(text, expected):
    assert parse_channel_list(text) == expected


def test_counts_number_on_from_the_running_maximum():
    plan = build_plan([PlanGroup("LA", "8"), PlanGroup("RB", "4x2", "sEEG"), PlanGroup("C", "20-21"),
                       PlanGroup("D", "3")])
    assert [g.channels for g in plan] == [list(range(1, 9)), list(range(9, 17)), [20, 21], [22, 23, 24]]


def test_unplugged_slots_count_in_contact_order():
    (group,) = build_plan([PlanGroup("la", "NAx2,1-6")])
    assert group.label == "LA"
    assert group.channels == [1, 2, 3, 4, 5, 6]
    assert group.contact_orders == [3, 4, 5, 6, 7, 8]


def test_single_channel_with_trailing_comma():
    (group,) = build_plan([PlanGroup("A", "5,")])
    assert group.channels == [5]


def test_groups_with_the_same_label_merge_into_an_explicit_list():
    plan = build_plan([PlanGroup("la", "8"), PlanGroup("RB", "4"), PlanGroup("LA", "2")])
    assert [g.label for g in plan] == ["LA", "RB"]
    assert plan[0].channels == [1, 2, 3, 4, 5, 6, 7, 8, 13, 14]
    # the merged specification reads back as the same channels
    (again,) = build_plan([PlanGroup("LA", plan[0].spec)])
    assert again.channels == plan[0].channels


@pytest.mark.parametrize("groups, message", [
    ([PlanGroup("", "4")], "no label"),
    ([PlanGroup("A", "")], "no channels"),
    ([PlanGroup("A", "1-4"), PlanGroup("B", "4-6")], "Channel 4 is used by both A and B"),
    ([PlanGroup("A", "1,1")], "appears twice"),
    ([PlanGroup("A", "4", "NOT-A-DEVICE")], "unknown type"),
    ([PlanGroup("A", "4"), PlanGroup("A", "2", "ECoG")], "different types"),
    ([PlanGroup("A", "NAx1,1-4", "DEV-4")], "has 4 contacts by design, but 5 slots"),
])
def test_validation(groups, message):
    with pytest.raises(PlanError) as error:
        build_plan(groups, {"DEV-4": 4})
    assert message in str(error.value)


def test_prototype_group():
    (group,) = build_plan([PlanGroup("LD", "4", "dev-4")], {"DEV-4": 4})
    assert group.is_prototype
    assert group.location_type == "iEEG"
    assert group.prototype == "dev-4"


@pytest.mark.parametrize("prefix, radius", [
    ("G", 2.0), ("Grid", 2.0), ("GRIDA", 2.0), ("LAmini", 0.5), ("LA", 1.0), ("RG", 1.0),
])
def test_default_radius(prefix, radius):
    assert default_radius(prefix) == radius


def test_format_and_explicit_spec():
    assert format_channels([None, None, 1, 2, 3, 4, 5, 6]) == "NAx2,1-6"
    assert format_channels([1, 2, 3, 5]) == "1-3,5"
    assert explicit_spec([7]) == "7,"
    assert build_plan([PlanGroup("A", explicit_spec([7]))])[0].channels == [7]


def test_plan_csv_round_trip():
    groups = [PlanGroup("LA", "NAx2,1-6", "sEEG", "left"), PlanGroup("G", "4x5", "ECoG")]
    again = read_plan_csv(io.StringIO(plan_to_csv(groups)))
    assert [g.as_dict() for g in again] == [g.as_dict() for g in groups]


def test_read_rave_plan_columns():
    text = "GroupLabel,Channels,Type,Hemisphere\nLA,1-4,sEEG,left\n"
    (group,) = read_plan_csv(io.StringIO(text))
    assert (group.label, group.spec, group.type, group.hemisphere) == ("LA", "1-4", "sEEG", "left")


def test_electrode_table_is_read_as_contacts_even_with_a_dimension_column():
    table = pd.DataFrame({
        "Electrode": [1, 2, 3, 4, 5, 6],
        "Label": ["LA3", "LA4", "LA5", "LA6", "RB1", "RB2"],
        "LabelPrefix": ["LA"] * 4 + ["RB"] * 2,
        "ContactOrder": [3, 4, 5, 6, 1, 2],
        "Dimension": ["NAx2,1-4"] * 4 + ["2"] * 2,
        "LocationType": ["sEEG"] * 4 + ["ECoG"] * 2,
        "Hemisphere": ["left"] * 4 + ["auto"] * 2,
    })
    groups = read_plan_csv(io.StringIO(table.to_csv(index=False)))
    assert [(g.label, g.spec, g.type, g.hemisphere) for g in groups] == [
        ("LA", "NAx2,1-4", "sEEG", "left"), ("RB", "5-6", "ECoG", "auto")]


def test_plan_from_contacts_keeps_devices_and_single_channels():
    rows = [
        {"Electrode": 9, "LabelPrefix": "LD", "ContactOrder": 1, "Prototype": "DEV-4", "LocationType": "iEEG"},
        {"Electrode": 3, "LabelPrefix": "X", "ContactOrder": 1, "Prototype": "", "LocationType": "EEG"},
    ]
    groups = plan_from_contacts(rows)
    assert [(g.label, g.spec, g.type) for g in groups] == [("X", "3,", "EEG"), ("LD", "9,", "DEV-4")]
