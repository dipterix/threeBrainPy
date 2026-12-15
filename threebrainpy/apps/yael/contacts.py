"""Contact table: one row per planned channel (pure Python + pandas, no shiny).

The table uses RAVE's ``electrodes.csv`` columns so the result moves between
RAVE, threeBrain (R) and ``threebrainpy.core.Brain.add_electrodes()``.
Coordinates are tkrRAS (mm); a contact whose ``Coord_x/y/z`` are all 0 is "not
localized", as in RAVE.
"""

import datetime
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .plan import PlanGroup, default_radius

ATLAS_SUFFIXES = ("aparc_a2009s_aseg", "aparc_aseg", "aparc_DKTatlas_aseg", "aseg")

FINAL_COLUMNS = [
    "Electrode", "Coord_x", "Coord_y", "Coord_z", "Label", "LabelPrefix", "Prototype",
    "ContactOrder", "Dimension", "Interpolation", "LocationType", "Radius", "Hemisphere",
    "MNI305_x", "MNI305_y", "MNI305_z", "FSIndex", "FSLabel",
] + ["FSLabel_" + s for s in ATLAS_SUFFIXES] + [
    "OrigCoord_x", "OrigCoord_y", "OrigCoord_z", "SurfaceElectrode", "DistanceShifted",
    "DistanceToPial", "SurfaceType", "VertexNumber", "Sphere_x", "Sphere_y", "Sphere_z",
    "T1R", "T1A", "T1S", "MNI152_x", "MNI152_y", "MNI152_z", "MRVoxel_I", "MRVoxel_J", "MRVoxel_K",
    "SubjectCode",
]

# Columns the working (unsaved) table keeps besides FINAL_COLUMNS
WORKING_EXTRA = ["FSIndex_" + s for s in ATLAS_SUFFIXES]

# Columns copied from the viewer's localization table into the contact table
VIEWER_COLUMNS = [
    "Coord_x", "Coord_y", "Coord_z", "OrigCoord_x", "OrigCoord_y", "OrigCoord_z",
    "MNI305_x", "MNI305_y", "MNI305_z", "FSIndex", "FSLabel",
    "SurfaceElectrode", "DistanceShifted", "DistanceToPial", "Sphere_x", "Sphere_y", "Sphere_z",
    "VertexNumber",
] + ["FSIndex_" + s for s in ATLAS_SUFFIXES] + ["FSLabel_" + s for s in ATLAS_SUFFIXES]

# Result columns kept when a plan change merges an existing table
RESULT_COLUMNS = VIEWER_COLUMNS + [
    "Radius", "Interpolation", "T1R", "T1A", "T1S", "MNI152_x", "MNI152_y", "MNI152_z",
    "MRVoxel_I", "MRVoxel_J", "MRVoxel_K",
]

INTERPOLATION_PATTERN = re.compile(r"^[0-9x,. ]+$")


def plan_table(groups: Iterable[PlanGroup], subject_code: str) -> pd.DataFrame:
    """A fresh contact table for a built plan (see `plan.build_plan`)."""
    rows = []
    for group in groups:
        for channel, order in zip(group.channels, group.contact_orders):
            rows.append({
                "Electrode": int(channel),
                "Label": "{}{}".format(group.label, order),
                "LabelPrefix": group.label,
                "Prototype": group.prototype,
                "ContactOrder": int(order),
                "Dimension": group.spec,
                "Interpolation": "default",
                "LocationType": group.location_type,
                "Radius": default_radius(group.label),
                "Hemisphere": group.hemisphere,
                "SurfaceElectrode": group.location_type == "ECoG",
                "SurfaceType": "pial",
                "FSIndex": 0,
                "FSLabel": "Unknown",
                "SubjectCode": subject_code,
            })
    table = pd.DataFrame(rows)
    return normalize_table(table, subject_code)


def normalize_table(table: pd.DataFrame, subject_code: Optional[str] = None) -> pd.DataFrame:
    """Add missing columns with RAVE defaults, fix types, order columns, sort by channel."""
    table = table.copy()
    numeric_zero = [c for c in FINAL_COLUMNS if re.match(
        r"^(Coord_|OrigCoord_|MNI305_|MNI152_|Sphere_|T1[RAS]$|MRVoxel_)", c)] + ["DistanceShifted", "DistanceToPial"]
    for column in FINAL_COLUMNS + WORKING_EXTRA:
        if column not in table.columns:
            if column in numeric_zero:
                table[column] = 0.0
            elif column == "VertexNumber":
                table[column] = -1
            elif column.startswith("FSIndex"):
                table[column] = 0
            elif column.startswith("FSLabel"):
                table[column] = "Unknown" if column == "FSLabel" else ""
            elif column == "Interpolation":
                table[column] = "default"
            elif column == "SurfaceType":
                table[column] = "pial"
            elif column == "Prototype":
                table[column] = ""
            elif column == "SubjectCode":
                table[column] = subject_code or ""
            elif column == "Hemisphere":
                table[column] = "auto"
            elif column == "Radius":
                table[column] = [default_radius(p) for p in table.get("LabelPrefix", [""] * len(table))]
            elif column == "SurfaceElectrode":
                table[column] = table.get("LocationType", pd.Series([""] * len(table))).astype(str) == "ECoG"
            else:
                table[column] = ""
    for column in numeric_zero:
        table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0.0).astype(float)
    integer = ["Electrode", "ContactOrder", "MRVoxel_I", "MRVoxel_J", "MRVoxel_K", "VertexNumber"] + \
        [c for c in table.columns if c.startswith("FSIndex")]
    for column in integer:
        default = -1 if column == "VertexNumber" else 0
        table[column] = pd.to_numeric(table[column], errors="coerce").fillna(default).round().astype(int)
    table["Radius"] = pd.to_numeric(table["Radius"], errors="coerce")
    missing_radius = table["Radius"].isna()
    if missing_radius.any():
        table.loc[missing_radius, "Radius"] = [default_radius(p) for p in table.loc[missing_radius, "LabelPrefix"]]
    table["SurfaceElectrode"] = table["SurfaceElectrode"].map(_as_bool)
    for column in ["Prototype", "Label", "LabelPrefix", "Dimension", "Interpolation", "LocationType",
                   "Hemisphere", "SurfaceType", "SubjectCode"] + [c for c in table.columns if c.startswith("FSLabel")]:
        table[column] = table[column].astype(object).fillna("").astype(str).replace({"nan": "", "NA": ""})
    table.loc[table["FSLabel"] == "", "FSLabel"] = "Unknown"
    table.loc[table["Interpolation"] == "", "Interpolation"] = "default"
    if subject_code:
        table["SubjectCode"] = subject_code
    ordered = FINAL_COLUMNS + WORKING_EXTRA
    extra = [c for c in table.columns if c not in ordered]
    table = table[ordered + extra]
    return table.sort_values(["Electrode"], kind="stable").reset_index(drop=True)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in ("TRUE", "T", "1", "YES")
    try:
        return bool(value) and value == value
    except (TypeError, ValueError):
        return False


def is_placed(table: pd.DataFrame) -> pd.Series:
    """True for contacts with a position (any non-zero coordinate)."""
    coords = table[["Coord_x", "Coord_y", "Coord_z"]].astype(float).fillna(0.0)
    return (coords.abs() > 1e-9).any(axis=1)


def group_index(table: pd.DataFrame, label: str) -> List[int]:
    """Row indices of a group, in contact order."""
    sub = table[table["LabelPrefix"] == label]
    return list(sub.sort_values(["ContactOrder", "Electrode"], kind="stable").index)


def group_progress(table: pd.DataFrame) -> Dict[str, Tuple[int, int]]:
    """``{label: (placed, total)}`` in table order of first channel."""
    placed = is_placed(table)
    result = {}
    for label in table.sort_values("Electrode")["LabelPrefix"].unique():
        mask = table["LabelPrefix"] == label
        result[label] = (int(placed[mask].sum()), int(mask.sum()))
    return result


def default_interpolation(table: pd.DataFrame, label: str, prototype_default: Optional[str] = None) -> str:
    """The viewer's `Interp Size` for a group: the stored value, the prototype's, or n - 2."""
    rows = table.loc[group_index(table, label)]
    for value in rows["Interpolation"]:
        if isinstance(value, str) and value.strip() and value != "default" and INTERPOLATION_PATTERN.match(value):
            return value.strip()
    if prototype_default:
        return str(prototype_default)
    return str(max(1, len(rows) - 2))


def viewer_params(row: pd.Series) -> dict:
    """Parameters to re-add a placed contact to the viewer (`add_localization_electrode`).

    The viewer recomputes brain shift from the clicked position, so ``Coord``
    is sent as ``OrigCoord`` when that is set (as RAVE does).
    """
    orig = [float(row.get("OrigCoord_" + a, 0.0) or 0.0) for a in "xyz"]
    coord = [float(row.get("Coord_" + a, 0.0) or 0.0) for a in "xyz"]
    position = orig if any(abs(v) > 1e-9 for v in orig) else coord
    params = {
        "Coord_x": position[0], "Coord_y": position[1], "Coord_z": position[2],
        "Label": str(row.get("Label", "")),
        "LabelPrefix": str(row.get("LabelPrefix", "")),
    }
    hemisphere = str(row.get("Hemisphere", "auto")).lower()
    if hemisphere in ("left", "right"):
        params["Hemisphere"] = hemisphere
    return params


def viewer_orders(viewer: pd.DataFrame) -> List[int]:
    """1-based localization order of each viewer row (row position when missing)."""
    if viewer is None or len(viewer) == 0:
        return []
    if "LocalizationOrder" in viewer.columns:
        orders = pd.to_numeric(viewer["LocalizationOrder"], errors="coerce")
        if orders.notna().all():
            return [int(v) for v in orders]
    return list(range(1, len(viewer) + 1))


def apply_viewer_table(table: pd.DataFrame, label: str, viewer: pd.DataFrame,
                       mapping: Sequence[int], plan_hemisphere: str = "auto",
                       interpolation: Optional[str] = None) -> Tuple[pd.DataFrame, List[int], int]:
    """Copy the viewer's localized contacts into a group's rows.

    The viewer row with localization order ``k`` goes to row ``mapping[k - 1]``
    of the table. `mapping` starts as the contacts re-sent when the group was
    shown (orders 1, 2, ...); orders beyond it take the group's next unplaced
    contacts in contact order, and the mapping is extended with them so it
    stays stable when the viewer reports again. The viewer's Interpolate
    replaces its last contact with the interpolated ones, in order along the
    shaft, so the mapping stays correct. Mapped contacts that the viewer no
    longer reports (removed there) are reset to "not localized".

    Returns:
        The updated table (a copy), the extended mapping, and the number of
        viewer rows that did not fit (more points than contacts).
    """
    table = table.copy()
    mapping = list(mapping)
    orders = viewer_orders(viewer)
    top = max(orders) if orders else 0
    if top > len(mapping):
        placed = is_placed(table)
        free = [i for i in group_index(table, label) if i not in mapping and not placed[i]]
        mapping.extend(free[:top - len(mapping)])
    extra = 0
    reported = set()
    for position, order in enumerate(orders):
        if 1 <= order <= len(mapping):
            _copy_viewer_row(table, mapping[order - 1], viewer.iloc[position], plan_hemisphere, interpolation)
            reported.add(order - 1)
        else:
            extra += 1
    gone = [mapping[k] for k in range(len(mapping)) if k not in reported]
    placed = is_placed(table)
    gone = [i for i in gone if placed[i]]
    if gone:
        table = clear_rows(table, gone, plan_hemisphere)
    return table, mapping, extra


def _copy_viewer_row(table, index, vrow, plan_hemisphere, interpolation):
    for column in VIEWER_COLUMNS:
        if column not in vrow.index:
            continue
        value = vrow[column]
        if column == "SurfaceElectrode":
            value = _as_bool(value)
        elif column.startswith("FSLabel"):
            value = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
        elif column.startswith("FSIndex") or column == "VertexNumber":
            value = int(float(value)) if value is not None and value == value and str(value) != "" else 0
        else:
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0
            if not np.isfinite(value):
                value = 0.0
        table.at[index, column] = value
    hemisphere = str(vrow.get("Hemisphere", "") or "").lower()
    if plan_hemisphere not in ("left", "right") and hemisphere in ("left", "right"):
        table.at[index, "Hemisphere"] = hemisphere
    if interpolation:
        table.at[index, "Interpolation"] = interpolation
    if not str(table.at[index, "FSLabel"]).strip():
        table.at[index, "FSLabel"] = "Unknown"


def clear_rows(table: pd.DataFrame, indices: Iterable[int], hemisphere: Optional[str] = None) -> pd.DataFrame:
    """Reset contacts to "not localized" (position, labels and derived columns).

    `hemisphere`, when given, is written back (the plan's value), since a
    localized contact may carry the hemisphere the viewer inferred.
    """
    table = table.copy()
    indices = list(indices)
    if hemisphere is not None:
        table.loc[indices, "Hemisphere"] = hemisphere
    for column in VIEWER_COLUMNS + ["T1R", "T1A", "T1S", "MNI152_x", "MNI152_y", "MNI152_z",
                                    "MRVoxel_I", "MRVoxel_J", "MRVoxel_K"]:
        if column.startswith("FSLabel"):
            table.loc[indices, column] = "Unknown" if column == "FSLabel" else ""
        elif column.startswith("FSIndex"):
            table.loc[indices, column] = 0
        elif column == "SurfaceElectrode":
            table.loc[indices, column] = table.loc[indices, "LocationType"] == "ECoG"
        elif column == "VertexNumber":
            table.loc[indices, column] = -1
        else:
            table.loc[indices, column] = 0.0
    return table


def merge_existing(plan: pd.DataFrame, existing: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """Carry localized contacts of an existing table into a (new) plan table.

    A contact is kept when its channel is still planned with the same label
    prefix and the same prototype; other localized contacts are dropped and
    listed in the returned notes.
    """
    notes = []
    if existing is None or len(existing) == 0:
        return plan, notes
    existing = normalize_table(existing)
    plan = plan.copy()
    placed = is_placed(existing)
    by_channel = {int(r.Electrode): r for r in plan.itertuples()}
    for index, row in existing.iterrows():
        if not placed[index]:
            continue
        channel = int(row["Electrode"])
        target = by_channel.get(channel)
        if target is None:
            notes.append("{} (channel {}) is no longer in the plan.".format(row["Label"], channel))
            continue
        if target.LabelPrefix != row["LabelPrefix"] or (target.Prototype or "") != (row["Prototype"] or ""):
            notes.append("{} (channel {}) changed group or device; its position was dropped.".format(
                row["Label"], channel))
            continue
        for column in RESULT_COLUMNS:
            if column in existing.columns:
                plan.at[target.Index, column] = row[column]
        if plan.at[target.Index, "Hemisphere"] == "auto" and row["Hemisphere"] in ("left", "right"):
            plan.at[target.Index, "Hemisphere"] = row["Hemisphere"]
    return normalize_table(plan), notes


def derive_columns(table: pd.DataFrame, norig, torig, xfm, mni305_to_mni152) -> pd.DataFrame:
    """Compute ``T1R/A/S``, ``MNI305``, ``MNI152`` and ``MRVoxel`` from tkrRAS.

    Same formulas as RAVE ``stage_localization``: T1 = Norig inv(Torig) tkr,
    MNI305 = xfm T1, MNI152 = MNI305_TO_MNI152 MNI305, MRVoxel = round(inv(Torig) tkr).
    Contacts that are not localized keep zeros.
    """
    table = table.copy()
    placed = is_placed(table).to_numpy()
    tkr = np.column_stack([table["Coord_x"], table["Coord_y"], table["Coord_z"], np.ones(len(table))]).T
    norig, torig, xfm, m152 = (np.asarray(m, dtype=float).reshape(4, 4) for m in (norig, torig, xfm, mni305_to_mni152))
    t1 = norig @ np.linalg.inv(torig) @ tkr
    mni305 = xfm @ t1
    mni152 = m152 @ mni305
    voxel = np.round(np.linalg.inv(torig) @ tkr)
    for name, values, axis in (
            (("T1R", "T1A", "T1S"), t1, None), (("MNI305_x", "MNI305_y", "MNI305_z"), mni305, None),
            (("MNI152_x", "MNI152_y", "MNI152_z"), mni152, None),
            (("MRVoxel_I", "MRVoxel_J", "MRVoxel_K"), voxel, None)):
        for k, column in enumerate(name):
            table[column] = np.where(placed, values[k], 0.0)
    for column in ("MRVoxel_I", "MRVoxel_J", "MRVoxel_K"):
        table[column] = table[column].astype(int)
    return table


def final_table(table: pd.DataFrame) -> pd.DataFrame:
    """The saved table: RAVE's final columns, booleans as TRUE/FALSE."""
    table = normalize_table(table)[FINAL_COLUMNS].copy()
    table["SurfaceElectrode"] = np.where(table["SurfaceElectrode"], "TRUE", "FALSE")
    return table


def write_csv(table: pd.DataFrame, path: str) -> str:
    """Write a CSV atomically (temp file + rename)."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def read_table(path: str) -> pd.DataFrame:
    return normalize_table(pd.read_csv(path, keep_default_na=False, na_values=["NA", "NaN", ""]))


def backup_file(path: str) -> Optional[str]:
    """Copy `path` to `<stem>.<timestamp>.csv`; returns the backup path."""
    if not os.path.isfile(path):
        return None
    stem, ext = os.path.splitext(path)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = "{}.{}{}".format(stem, stamp, ext)
    with open(path, "rb") as src, open(backup, "wb") as dst:
        dst.write(src.read())
    return backup
