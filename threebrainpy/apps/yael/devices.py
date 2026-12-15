"""Device (prototype) groups: control points, rigid fit, contact positions.

Pure Python + numpy + pandas (no shiny). A device group is localized by its
control points: the viewer reports them as its localized "contacts" in order,
the rigid fit (`threebrainpy.core.prototypes.fit_transform`) places the device,
and every contact position follows from the fitted transform, by
``ContactOrder`` (so unplugged ``NAx`` slots stay correct).
"""

import functools
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...core.prototypes import contact_positions, fit_transform, load_prototype, register_points_rigid
from .contacts import ATLAS_SUFFIXES, clear_rows, group_index, is_placed, viewer_orders

COORD = ["Coord_x", "Coord_y", "Coord_z"]
ORIG = ["OrigCoord_x", "OrigCoord_y", "OrigCoord_z"]


@functools.lru_cache(maxsize=None)
def get_prototype(name: str):
    """The `ElectrodePrototype` named `name` (cached; raises `KeyError` if unknown)."""
    return load_prototype(name)


def instance_name(subject_code: str, proto) -> str:
    """The viewer object name of a device shown for localization."""
    return "{}, Prototype - {}".format(subject_code, proto.type)


def n_control_points(proto) -> int:
    points = proto.model_control_points
    return 0 if points is None else int(points.shape[0])


def control_point_orders(proto) -> np.ndarray:
    """1-based contact of each control point (NaN when a point is not a contact)."""
    k = n_control_points(proto)
    orders = proto.model_control_point_orders
    if orders is None or len(orders) != k:
        return np.full(k, np.nan)
    return np.asarray(orders, dtype=float)


def viewer_params(proto, m44=None) -> dict:
    """Parameters for `add_localization_electrode` that draw the device.

    The transform is sent row-major, as R `ElectrodePrototype$as_list()` does.
    """
    params = dict(proto.data)
    params["name"] = proto.type
    params["is_prototype"] = True
    m44 = np.eye(4) if m44 is None else np.asarray(m44, dtype=float).reshape(4, 4)
    params["transform"] = [float(v) for v in m44.reshape(-1)]
    params["world_control_points"] = []
    params["world_up"] = None
    return params


def empty_points(proto) -> np.ndarray:
    return np.full((n_control_points(proto), 3), np.nan)


def restore_points(table: pd.DataFrame, label: str, proto) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Control points and transform of a device group, rebuilt from its contacts.

    Used when a group is shown without in-memory state (for example after
    resuming from a saved table). With at least 2 localized contacts, the
    transform is the rigid fit of the model contact centers onto them;
    control points that are contacts take the contact positions, other
    control points follow the transform.
    """
    points = empty_points(proto)
    placed = is_placed(table)
    known = {}
    for index in group_index(table, label):
        if placed[index]:
            known[int(table.at[index, "ContactOrder"])] = table.loc[index, COORD].to_numpy(dtype=float)
    centers = proto.contact_center
    m44 = None
    usable = sorted(k for k in known if centers is not None and 1 <= k <= centers.shape[0])
    if len(usable) >= 2:
        m44 = register_points_rigid(centers[[k - 1 for k in usable]], np.array([known[k] for k in usable]))
    model = proto.model_control_points
    for i, order in enumerate(control_point_orders(proto)):
        if order == order and int(order) in known:
            points[i] = known[int(order)]
        elif m44 is not None:
            points[i] = (m44 @ np.append(model[i], 1.0))[:3]
    return points, m44


def points_from_viewer(proto, viewer: pd.DataFrame) -> np.ndarray:
    """Control points from the viewer's localization table (localization order k = point k)."""
    points = empty_points(proto)
    if viewer is None or len(viewer) == 0:
        return points
    values = viewer[COORD].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    for position, order in enumerate(viewer_orders(viewer)):
        if 1 <= order <= len(points):
            points[order - 1] = values[position]
    return points


def place_contacts(table: pd.DataFrame, label: str, proto, points: np.ndarray,
                   transform=None, hemisphere: str = "auto") -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Set the group's contact positions from the control points.

    With 2 or more control points the device is fitted (keeping the roll of
    `transform` for collinear points, as R does) and every contact gets its
    position. With fewer, only control points that are contacts are placed.
    Contacts without a position are reset to "not localized" (with the
    plan's `hemisphere`).

    Returns:
        The updated table (a copy) and the fitted transform (or None).
    """
    table = table.copy()
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    complete = ~np.isnan(points).any(axis=1)
    m44 = None
    positions = np.full((proto.n_channels, 3), np.nan)
    if complete.sum() >= 2:
        try:
            m44 = fit_transform(proto, points, transform=transform)
            found = contact_positions(proto, m44=m44, world_points=points)
            if found is not None:
                positions = np.asarray(found, dtype=float)
        except (ValueError, np.linalg.LinAlgError):
            m44 = None
    if m44 is None:
        orders = control_point_orders(proto)
        for i in np.flatnonzero(complete):
            if orders[i] == orders[i] and 1 <= int(orders[i]) <= proto.n_channels:
                positions[int(orders[i]) - 1] = points[i]
    missing = []
    for index in group_index(table, label):
        order = int(table.at[index, "ContactOrder"])
        if 1 <= order <= len(positions) and not np.isnan(positions[order - 1]).any():
            xyz = positions[order - 1]
            for column, value in zip(COORD + ORIG, list(xyz) + list(xyz)):
                table.at[index, column] = float(value)
            table.at[index, "SurfaceElectrode"] = False
            table.at[index, "DistanceShifted"] = 0.0
        else:
            missing.append(index)
    if missing:
        table = clear_rows(table, missing, hemisphere)
    return table, m44


def rotate(m44, direction: Sequence[float], angle: float) -> np.ndarray:
    """Apply the viewer's shaft rotation (`localization_addQuaternion`) to a transform.

    Mirrors RAVE: the quaternion is ``(direction * sin(angle), cos(angle))``
    and pre-multiplies the rotation part; the translation is kept.
    """
    d = np.asarray(direction, dtype=float).reshape(3)
    x, y, z = d * np.sin(angle)
    w = np.cos(angle)
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0:
        return np.asarray(m44, dtype=float).copy()
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    out = np.asarray(m44, dtype=float).reshape(4, 4).copy()
    out[:3, :3] = rotation @ out[:3, :3]
    return out


def positions_from_transform(table: pd.DataFrame, label: str, proto, m44, points) -> pd.DataFrame:
    """Contact positions after the transform changed (e.g. a shaft rotation)."""
    table = table.copy()
    found = contact_positions(proto, m44=m44, world_points=points)
    if found is None:
        return table
    found = np.asarray(found, dtype=float)
    for index in group_index(table, label):
        order = int(table.at[index, "ContactOrder"])
        if 1 <= order <= len(found) and not np.isnan(found[order - 1]).any():
            for column, value in zip(COORD + ORIG, list(found[order - 1]) * 2):
                table.at[index, column] = float(value)
    return table


def label_contacts(table: pd.DataFrame, label: str, hemisphere: str, atlases, norig, torig) -> pd.DataFrame:
    """FreeSurfer labels for the group's localized contacts (`core.fslabels`).

    `hemisphere` is the plan's (``auto`` infers it per contact, as the viewer does).
    """
    from ...core.fslabels import compute_fs_labels
    table = table.copy()
    placed = is_placed(table)
    indices = [i for i in group_index(table, label) if placed[i]]
    if not indices:
        return table
    labels = compute_fs_labels(table.loc[indices, COORD].to_numpy(dtype=float), hemisphere=hemisphere,
                               atlases=atlases, norig=norig, torig=torig)
    columns = ["FSIndex", "FSLabel"] + ["FSIndex_" + s for s in ATLAS_SUFFIXES] + \
        ["FSLabel_" + s for s in ATLAS_SUFFIXES]
    for column in columns:
        if column in labels.columns:
            table.loc[indices, column] = labels[column].to_numpy()
    if hemisphere not in ("left", "right") and "Hemisphere" in labels.columns:
        table.loc[indices, "Hemisphere"] = labels["Hemisphere"].to_numpy()
    return table
