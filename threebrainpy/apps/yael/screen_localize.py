"""Localize screen: place each group's contacts in the viewer (Shiny module).

The viewer shows one group at a time, like RAVE's localization module. Its
localized contacts arrive as the `localization_table` input; viewer contact
``k`` (localization order) goes to the group's ``k``-th mapped channel (see
`contacts.apply_viewer_table`). Device groups are localized by their control
points and placed by a rigid fit (see `devices`).
"""

import datetime
import os
import traceback

import numpy as np
import pandas as pd
from shiny import module, reactive, render, req, ui
from shiny.types import SilentException

from ...core.brain import MNI305_TO_MNI152
from .._proxy import BrainProxy
from .._render import output_brain, render_brain
from . import contacts as ct
from . import devices
from .plan import plan_to_csv

UNSAVED = "electrodes_unsaved.csv"
SAVED = "electrodes.csv"
PLAN = "electrode_plan.csv"


@module.ui
def localize_ui():
    return ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("group", "Electrode group", choices=[], width="100%"),
            ui.output_ui("group_note"),
            ui.div(ui.output_data_frame("contacts"), class_="yael-contacts"),
            ui.div(
                ui.input_action_button("undo", "Undo last", class_="btn-sm btn-outline-secondary"),
                ui.input_action_button("relocalize", "Re-localize selected",
                                       class_="btn-sm btn-outline-secondary"),
                ui.input_action_button("reset", "Reset group", class_="btn-sm btn-outline-danger"),
                class_="d-flex flex-wrap gap-1",
            ),
            ui.output_ui("status"),
            ui.input_action_button("save", "Save electrodes.csv", class_="btn-primary"),
            ui.input_action_button("back", "Back to plan", class_="btn-outline-secondary"),
            width=430,
            open="always",
        ),
        output_brain("viewer", height="calc(100vh - 110px)"),
        ui.tags.style(".yael-contacts td, .yael-contacts th "
                      "{white-space: nowrap; font-size: 0.85rem; padding: 0.15rem 0.4rem;}"),
    )


@module.server
def localize_server(input, output, session, state, on_back):
    proxy = BrainProxy("viewer")
    # Viewer bookkeeping (not reactive): the group shown, viewer order -> table
    # row, the row waiting for a new position, per-device control points.
    shown = {"label": None, "mapping": [], "relocalize": None, "loaded": False, "edit_mode": False}
    device_memory = {}
    atlas_memory = {}
    show_counter = reactive.value(0)
    autosaved = reactive.value(None)

    def request_show():
        show_counter.set(show_counter.get() + 1)

    def plan_groups():
        return {g.label: g for g in (state.plan() or [])}

    def selected_group():
        try:
            return input.group()
        except SilentException:
            return None

    # ---- viewer -----------------------------------------------------------
    @render_brain
    def viewer():
        brain = state.brain()
        req(brain is not None)
        return brain

    @reactive.effect
    @reactive.event(state.brain)
    def _new_brain():
        shown.update(label=None, mapping=[], relocalize=None, loaded=False, edit_mode=False)
        device_memory.clear()
        atlas_memory.clear()

    @reactive.effect
    @reactive.event(state.plan)
    def _new_plan():
        device_memory.clear()
        shown.update(label=None, mapping=[], relocalize=None)
        request_show()

    @reactive.effect
    @reactive.event(proxy.data_loaded)
    def _loaded():
        shown["loaded"] = True
        shown["edit_mode"] = False
        request_show()

    # ---- group selector -------------------------------------------------
    @reactive.effect
    def _choices():
        plan = state.plan()
        table = state.table()
        req(plan, table is not None)
        progress = ct.group_progress(table)
        choices = {}
        for group in plan:
            placed, total = progress.get(group.label, (0, 0))
            choices[group.label] = "{}  ({}/{})  {}".format(group.label, placed, total, group.type)
        with reactive.isolate():
            selected = selected_group()
        if selected not in choices:
            selected = plan[0].label
        ui.update_select("group", choices=choices, selected=selected)

    @reactive.effect
    @reactive.event(show_counter, selected_group)
    async def _show():
        label = selected_group()
        if not shown["loaded"] or not label or label not in plan_groups():
            return
        try:
            await show_group(label)
        except Exception as e:  # keep the session alive; report the problem
            traceback.print_exc()
            ui.notification_show("Could not show {}: {}".format(label, e), type="error")

    # ---- helpers ----------------------------------------------------------
    def edit_mode():
        return "CT/volume" if (state.config() or {}).get("has_ct") else "MRI slice"

    def atlases():
        config = state.config()
        key = config["fs_dir"]
        if key not in atlas_memory:
            from ...core.fslabels import load_fs_label_atlases
            atlas_memory.clear()
            atlas_memory[key] = load_fs_label_atlases(os.path.join(key, "mri"))
        return atlas_memory[key]

    def device(label, table, proto):
        memory = device_memory.get(label)
        if memory is None:
            points, m44 = devices.restore_points(table, label, proto)
            memory = {"points": points, "m44": m44}
            device_memory[label] = memory
        return memory

    def commit(table):
        """Store the table and autosave it to `electrodes_unsaved.csv`."""
        state.table.set(table)
        config = state.config()
        path = os.path.join(config["out_dir"], UNSAVED)
        try:
            ct.write_csv(table, path)
            autosaved.set(datetime.datetime.now().strftime("%H:%M:%S"))
        except OSError as e:
            ui.notification_show("Autosave failed ({}): {}".format(path, e), type="error")

    def relabel_device_contacts(table, label, group):
        brain = state.brain()
        return devices.label_contacts(table, label, group.hemisphere, atlases(),
                                      brain.vox2ras.mat, brain.vox2ras_tkr.mat)

    async def show_group(label):
        """Show one group in the viewer (RAVE `show_group`, module_server.R:675-891)."""
        table = state.table()
        group = plan_groups()[label]
        mode = edit_mode()
        shown.update(label=label, mapping=[], relocalize=None)
        ui.notification_remove("relocalize")
        await proxy.clear_localization(update_shiny=False)
        await proxy.set_incoming_localization_hemisphere(group.hemisphere)
        hemisphere = {"Hemisphere": group.hemisphere} if group.hemisphere in ("left", "right") else {}
        positions = []
        prototype_default = None
        if group.is_prototype:
            proto = devices.get_prototype(group.prototype)
            prototype_default = proto.data.get("default_interpolation")
            memory = device(label, table, proto)
            await proxy.add_localization_electrode(devices.viewer_params(proto, memory["m44"]))
            names = point_labels(table, label, proto)
            for k, point in enumerate(memory["points"]):
                if np.isnan(point).any():
                    break
                params = {"Coord_x": float(point[0]), "Coord_y": float(point[1]), "Coord_z": float(point[2]),
                          "Label": names[k], "LabelPrefix": label, "mode": mode}
                params.update(hemisphere)
                await proxy.add_localization_electrode(params)
                shown["mapping"].append(k)
                positions.append(point)
        else:
            placed = ct.is_placed(table)
            for index in ct.group_index(table, label):
                if not placed[index]:
                    continue
                params = ct.viewer_params(table.loc[index])
                params["mode"] = mode
                await proxy.add_localization_electrode(params)
                shown["mapping"].append(index)
                positions.append(np.array([params["Coord_x"], params["Coord_y"], params["Coord_z"]]))
        await proxy.refresh_localization_table()

        controllers = {}
        if not shown["edit_mode"] or proxy.controllers().get("Edit Mode") in ("disabled", "refine", None):
            controllers["Edit Mode"] = mode
            shown["edit_mode"] = True
        controllers["Interp Size"] = ct.default_interpolation(table, label, prototype_default)
        await proxy.set_controllers(controllers)
        await proxy.set_controllers(brain_shift(table, label))

        if len(positions) >= 2:
            direction = positions[0] - positions[1]
            norm = float(np.sqrt(np.sum(direction ** 2)))
            if norm > 0:
                direction = direction / norm
            await proxy.set_text_decoration(label, label, list(positions[0] + direction * 6), font_size=3)
        else:
            await proxy.delete_text_decoration(label)

    def point_labels(table, label, proto):
        """Viewer labels of device control points: the contact label, or `<prefix>-CP<k>`."""
        by_order = {int(table.at[i, "ContactOrder"]): table.at[i, "Label"] for i in ct.group_index(table, label)}
        names = []
        for k, order in enumerate(devices.control_point_orders(proto)):
            if order == order and int(order) in by_order:
                names.append(by_order[int(order)])
            else:
                names.append("{}-CP{}".format(label, k + 1))
        return names

    def brain_shift(table, label):
        """`Brain Shift` / `Max Shift` as RAVE sets them (module_server.R:860-888)."""
        rows = table.loc[ct.group_index(table, label)]
        surface = rows["SurfaceElectrode"].astype(bool)
        if not surface.any():
            return {"Brain Shift": "disabled"}
        max_shift = float(max(rows["DistanceShifted"].max(), 0))
        if not surface.all():
            return {"Brain Shift": "hard threshold", "Max Shift": float(np.ceil(max_shift * 10) / 10)}
        return {"Brain Shift": "soft threshold", "Max Shift": max_shift}

    def stale(viewer, table, label):
        """True when the viewer still reports another group (a table sent before a switch)."""
        if "Label" not in viewer.columns or len(viewer) == 0:
            return False
        others = set(table.loc[table["LabelPrefix"] != label, "Label"])
        return bool(set(viewer["Label"].astype(str)) & others)

    async def name_new_contacts(table, before, after):
        """Give new viewer contacts their channel labels (no table broadcast)."""
        for k in range(before, len(after)):
            index = after[k]
            await proxy.set_localization_electrode(
                k + 1, {"Label": table.at[index, "Label"], "LabelPrefix": table.at[index, "LabelPrefix"]},
                update_shiny=False)

    # ---- viewer reports -------------------------------------------------
    @reactive.effect
    @reactive.event(lambda: proxy.get("localization_table"))
    async def _viewer_table():
        label = shown["label"]
        table = state.table()
        group = plan_groups().get(label) if label else None
        if group is None or table is None:
            return
        viewer = proxy.localization_table()
        if stale(viewer, table, label):
            return
        try:
            if group.is_prototype:
                await update_device(viewer, table, label, group)
            else:
                await update_spheres(viewer, table, label, group)
        except Exception as e:  # keep the session alive; report the problem
            traceback.print_exc()
            ui.notification_show("Could not update {}: {}".format(label, e), type="error")

    async def update_spheres(viewer, table, label, group):
        interpolation = proxy.controllers().get("Interp Size")
        interpolation = str(interpolation) if interpolation not in (None, "") else None
        mapping = shown["mapping"]
        target = shown["relocalize"]
        orders = ct.viewer_orders(viewer)
        if target is not None and orders and max(orders) == len(mapping) + 1:
            # the newest contact is the new position of the selected one
            newest = viewer.iloc[[orders.index(max(orders))]].copy()
            newest["LocalizationOrder"] = 1
            updated, _, _ = ct.apply_viewer_table(table, label, newest, [target], group.hemisphere,
                                                  interpolation)
            shown["relocalize"] = None
            ui.notification_remove("relocalize")
            commit(updated)
            request_show()
            return
        if target is not None:
            shown["relocalize"] = None
            ui.notification_remove("relocalize")
        before = len(mapping)
        updated, mapping, extra = ct.apply_viewer_table(table, label, viewer, mapping, group.hemisphere,
                                                        interpolation)
        shown["mapping"] = mapping
        if extra:
            ui.notification_show(
                "{} has no more channels: {} extra point(s) in the viewer are not saved.".format(label, extra),
                type="warning", id="extra")
        await name_new_contacts(updated, before, mapping)
        if not updated.equals(table):
            commit(updated)

    async def update_device(viewer, table, label, group):
        proto = devices.get_prototype(group.prototype)
        memory = device(label, table, proto)
        points = devices.points_from_viewer(proto, viewer)
        orders = ct.viewer_orders(viewer)
        extra = sum(1 for o in orders if o > len(points))
        if extra:
            ui.notification_show(
                "{} has {} control points: {} extra point(s) are not used.".format(label, len(points), extra),
                type="warning", id="extra")
        updated, m44 = devices.place_contacts(table, label, proto, points, transform=memory["m44"],
                                              hemisphere=group.hemisphere)
        memory["points"] = points
        if m44 is not None:
            memory["m44"] = m44
            await proxy.set_matrix_world(devices.instance_name(state.config()["subject"], proto), m44)
        updated = relabel_device_contacts(updated, label, group)
        before = len(shown["mapping"])
        shown["mapping"] = [k for k in range(len(points)) if not np.isnan(points[k]).any()]
        names = point_labels(updated, label, proto)
        for k in range(before, len(shown["mapping"])):
            await proxy.set_localization_electrode(k + 1, {"Label": names[k], "LabelPrefix": label},
                                                   update_shiny=False)
        if not updated.equals(table):
            commit(updated)

    @reactive.effect
    @reactive.event(proxy.localization_add_quaternion)
    async def _rotate():
        quaternion = proxy.localization_add_quaternion()
        label = shown["label"]
        group = plan_groups().get(label) if label else None
        if not isinstance(quaternion, dict) or group is None or not group.is_prototype:
            return
        table = state.table()
        proto = devices.get_prototype(group.prototype)
        memory = device(label, table, proto)
        if memory["m44"] is None:
            return
        try:
            m44 = devices.rotate(memory["m44"], quaternion["direction"], float(quaternion["degreeRad"]))
        except (KeyError, TypeError, ValueError):
            return
        memory["m44"] = m44
        await proxy.set_matrix_world(devices.instance_name(state.config()["subject"], proto), m44)
        updated = devices.positions_from_transform(table, label, proto, m44, memory["points"])
        commit(relabel_device_contacts(updated, label, group))

    # ---- sidebar ----------------------------------------------------------
    def group_rows():
        table = state.table()
        label = input.group()
        req(table is not None, label)
        return table.loc[ct.group_index(table, label)]

    @render.ui
    def group_note():
        label = input.group()
        group = plan_groups().get(label)
        req(group)
        if group.is_prototype:
            proto = devices.get_prototype(group.prototype)
            text = ("Device {}: click its {} control points in order; the device is fitted to them. "
                    "Key 4 rotates the shaft.").format(proto.type, devices.n_control_points(proto))
        else:
            text = "Click each contact in channel order; Interpolate fills the contacts between two clicks."
        return ui.tags.small(text, class_="text-muted d-block mb-2")

    @render.data_frame
    def contacts():
        rows = group_rows()
        table = state.table()
        placed = ct.is_placed(table)[rows.index]
        frame = pd.DataFrame({
            "Label": rows["Label"].to_numpy(),
            "Channel": rows["Electrode"].to_numpy(),
            "x": rows["Coord_x"].round(1).to_numpy(),
            "y": rows["Coord_y"].round(1).to_numpy(),
            "z": rows["Coord_z"].round(1).to_numpy(),
            "FSLabel": np.where(placed.to_numpy(), rows["FSLabel"].to_numpy(), ""),
        })
        return render.DataGrid(frame, selection_mode="row", height="320px", width="100%")

    def selected_index():
        selection = contacts.cell_selection()
        positions = list(selection.get("rows", ())) if selection else []
        if not positions:
            return None
        rows = group_rows()
        return rows.index[positions[0]] if positions[0] < len(rows) else None

    @reactive.effect
    @reactive.event(contacts.cell_selection)
    async def _focus():
        index = selected_index()
        table = state.table()
        if index is None or not ct.is_placed(table)[index]:
            return
        await proxy.set_plane(*[float(table.at[index, c]) for c in ("Coord_x", "Coord_y", "Coord_z")])

    @render.ui
    def status():
        table = state.table()
        label = input.group()
        req(table is not None, label)
        rows = table.loc[ct.group_index(table, label)]
        placed = ct.is_placed(table)[rows.index]
        lines = ["{}: {} of {} contacts localized.".format(label, int(placed.sum()), len(rows))]
        if not placed.all() and not plan_groups()[label].is_prototype:
            nxt = rows[~placed.to_numpy()].iloc[0]
            lines.append("Next click goes to {} (channel {}).".format(nxt["Label"], int(nxt["Electrode"])))
        total = ct.is_placed(table)
        lines.append("All groups: {} of {} localized.".format(int(total.sum()), len(table)))
        if autosaved() is not None:
            lines.append("Autosaved at {}.".format(autosaved()))
        return ui.div(*[ui.div(line) for line in lines], class_="small my-2")

    @reactive.effect
    @reactive.event(input.relocalize)
    def _relocalize():
        index = selected_index()
        group = plan_groups().get(input.group())
        if index is None or group is None:
            ui.notification_show("Select a contact in the table first.", type="warning")
            return
        if group.is_prototype:
            ui.notification_show("For devices, use Undo last or the viewer's refine mode to move a "
                                 "control point.", type="warning")
            return
        shown["relocalize"] = index
        ui.notification_show("Click the new position of {} in the viewer.".format(
            state.table().at[index, "Label"]), duration=None, id="relocalize")

    @reactive.effect
    @reactive.event(input.undo)
    def _undo():
        label = shown["label"]
        group = plan_groups().get(label) if label else None
        if group is None:
            return
        table = state.table()
        if group.is_prototype:
            proto = devices.get_prototype(group.prototype)
            memory = device(label, table, proto)
            done = [k for k in range(len(memory["points"])) if not np.isnan(memory["points"][k]).any()]
            if not done:
                ui.notification_show("Nothing to undo in {}.".format(label), type="warning")
                return
            memory["points"][done[-1]] = np.nan
            updated, m44 = devices.place_contacts(table, label, proto, memory["points"],
                                                  transform=memory["m44"], hemisphere=group.hemisphere)
            if m44 is not None:
                memory["m44"] = m44
            commit(relabel_device_contacts(updated, label, group))
        else:
            if not shown["mapping"]:
                ui.notification_show("Nothing to undo in {}.".format(label), type="warning")
                return
            commit(ct.clear_rows(table, [shown["mapping"][-1]], group.hemisphere))
        request_show()

    @reactive.effect
    @reactive.event(input.reset)
    def _ask_reset():
        label = input.group()
        if not label:
            return
        ui.modal_show(ui.modal(
            "Remove the positions of every contact in {}?".format(label),
            title="Reset group",
            footer=ui.TagList(ui.modal_button("Cancel"),
                              ui.input_action_button("reset_confirm", "Reset", class_="btn-danger")),
            easy_close=True,
        ))

    @reactive.effect
    @reactive.event(input.reset_confirm)
    def _reset():
        ui.modal_remove()
        label = input.group()
        group = plan_groups().get(label)
        if group is None:
            return
        table = state.table()
        if group.is_prototype:
            proto = devices.get_prototype(group.prototype)
            device_memory[label] = {"points": devices.empty_points(proto), "m44": None}
        commit(ct.clear_rows(table, ct.group_index(table, label), group.hemisphere))
        request_show()

    @reactive.effect
    @reactive.event(input.save)
    def _save():
        table = state.table()
        brain = state.brain()
        config = state.config()
        req(table is not None, brain is not None, config)
        out_dir = config["out_dir"]
        try:
            derived = ct.derive_columns(table, brain.vox2ras.mat, brain.vox2ras_tkr.mat,
                                        brain.ras2mni_305.mat, MNI305_TO_MNI152.mat)
            ct.write_csv(ct.final_table(derived), os.path.join(out_dir, SAVED))
            with open(os.path.join(out_dir, PLAN), "w") as f:
                f.write(plan_to_csv(state.plan() or []))
            unsaved = os.path.join(out_dir, UNSAVED)
            if os.path.exists(unsaved):
                os.remove(unsaved)
        except OSError as e:
            ui.notification_show("Could not save to {}: {}".format(out_dir, e), type="error")
            return
        state.table.set(derived)
        autosaved.set(None)
        placed = int(ct.is_placed(derived).sum())
        ui.notification_show("Saved {} contacts ({} localized) to {}.".format(
            len(derived), placed, os.path.join(out_dir, SAVED)), type="message")

    @reactive.effect
    @reactive.event(input.back)
    def _back():
        on_back()
