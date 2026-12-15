"""Plan screen: electrode groups and their channels (Shiny module)."""

import functools
import io
import os

import pandas as pd
from shiny import module, reactive, render, req, ui

from . import contacts as ct
from .plan import (HEMISPHERES, LOCATION_TYPES, PlanError, PlanGroup, build_plan, plan_from_contacts,
                   plan_to_csv, read_plan_csv)


# `render.download` was renamed `render.download_button` in newer shiny releases
_download = getattr(render, "download_button", None) or render.download


@functools.lru_cache(maxsize=1)
def prototype_catalog():
    """``{NAME: {"n_channels", "description", "default_interpolation"}}`` of the available prototypes."""
    from ...core.prototypes import list_electrode_prototypes, load_prototype
    catalog = {}
    for name in sorted(list_electrode_prototypes()):
        try:
            proto = load_prototype(name)
        except Exception:  # a broken user prototype should not stop the app
            continue
        catalog[name] = {
            "n_channels": int(proto.n_channels),
            "description": proto.description or "",
            "default_interpolation": proto.data.get("default_interpolation"),
        }
    return catalog


def saved_plan(out_dir, table):
    """The groups in `<out_dir>/electrode_plan.csv` when they plan exactly the table's channels.

    The saved plan keeps what the user typed (channel syntax, "auto"
    hemispheres); otherwise the plan is rebuilt from the table.
    """
    path = os.path.join(out_dir, "electrode_plan.csv")
    if not os.path.isfile(path):
        return None
    try:
        saved = read_plan_csv(path)
        built = build_plan(saved, {k: v["n_channels"] for k, v in prototype_catalog().items()})
    except Exception:  # unreadable or invalid: rebuild from the table instead
        return None
    planned = {(g.label, int(c)) for g in built for c in g.channels}
    in_table = {(str(label), int(channel)) for label, channel in zip(table["LabelPrefix"], table["Electrode"])}
    return saved if planned == in_table else None


def type_choices():
    catalog = prototype_catalog()
    choices = {"Location types": {t: t for t in LOCATION_TYPES}}
    if catalog:
        choices["Device prototypes"] = {name: name for name in catalog}
    return choices


@module.ui
def plan_ui():
    return ui.div(
        ui.h3("Electrode plan"),
        ui.output_ui("resume_note"),
        ui.layout_columns(
            ui.card(
                ui.card_header("Group"),
                ui.input_text("label", "Label prefix", placeholder="e.g. LA"),
                ui.input_text("channels", "Channels",
                              placeholder="12  |  4x5  |  1-6,8  |  NAx2,1-6  |  5,"),
                ui.input_select("type", "Type", choices=type_choices(), selected="iEEG"),
                ui.output_ui("type_info"),
                ui.input_select("hemisphere", "Hemisphere", choices=list(HEMISPHERES), selected="auto"),
                ui.div(
                    ui.input_action_button("add", "Add group", class_="btn-primary"),
                    ui.input_action_button("update", "Update selected"),
                    ui.input_action_button("remove", "Remove selected", class_="btn-outline-danger"),
                    class_="d-flex gap-2 flex-wrap",
                ),
                ui.tags.small(
                    "Channels: a count numbers on from the largest channel above it; a list "
                    "names channels; NAx2 marks two unplugged contacts; '5,' is channel 5.",
                    class_="text-muted mt-2"),
            ),
            ui.card(
                ui.card_header("Groups"),
                ui.output_data_frame("groups_table"),
                ui.output_ui("validation"),
                ui.div(
                    ui.input_file("import_csv", None, accept=[".csv"], button_label="Import CSV",
                                  placeholder="electrode_plan.csv or electrodes.csv"),
                    ui.download_button("export_csv", "Export CSV"),
                    class_="d-flex gap-2 align-items-start",
                ),
            ),
            col_widths=(4, 8),
        ),
        ui.div(
            ui.input_action_button("back", "Back"),
            ui.input_action_button("start", "Start localizing", class_="btn-primary btn-lg"),
            class_="d-flex gap-2 justify-content-end",
        ),
        class_="yael-plan p-3",
    )


@module.server
def plan_server(input, output, session, state, on_back, on_start):
    groups = state.plan_groups
    notice = reactive.value(None)

    # ---- resume when a subject is loaded ------------------------------
    @reactive.effect
    @reactive.event(state.config)
    def _resume():
        config = state.config()
        if not config:
            return
        state.existing.set(None)
        state.table.set(None)
        for name in ("electrodes_unsaved.csv", "electrodes.csv"):
            path = os.path.join(config["out_dir"], name)
            if os.path.isfile(path):
                try:
                    table = ct.read_table(path)
                except Exception as e:
                    notice.set(("warning", "Could not read {}: {}".format(path, e)))
                    continue
                table = table[table["SubjectCode"].isin(["", config["subject"]])] if "SubjectCode" in table else table
                state.existing.set(table)
                rows = table.to_dict("records")
                groups.set(saved_plan(config["out_dir"], table) or plan_from_contacts(rows))
                n_placed = int(ct.is_placed(table).sum())
                notice.set(("info", "Resumed from {} ({} of {} contacts localized).".format(
                    path, n_placed, len(table))))
                return
        notice.set(None)
        if not groups():
            groups.set([])

    @render.ui
    def resume_note():
        value = notice()
        if not value:
            return None
        kind, text = value
        return ui.div(text, class_="alert alert-{} py-2".format(kind))

    # ---- form -----------------------------------------------------------
    @render.ui
    def type_info():
        name = input.type()
        info = prototype_catalog().get(name)
        if not info:
            return None
        text = "{} contacts on this device.".format(info["n_channels"])
        if info["description"]:
            text += " " + info["description"]
        return ui.tags.small(text, class_="text-muted d-block mb-2")

    def form_group():
        return PlanGroup(input.label(), input.channels(), input.type(), input.hemisphere())

    def selected_row():
        rows = groups_table.cell_selection().get("rows", ()) if groups_table.cell_selection() else ()
        return rows[0] if rows else None

    @reactive.effect
    @reactive.event(input.add)
    def _add():
        group = form_group()
        if not group.label or not group.spec:
            ui.notification_show("Enter a label and the channels.", type="warning")
            return
        groups.set(list(groups()) + [group])
        ui.update_text("label", value="")
        ui.update_text("channels", value="")

    @reactive.effect
    @reactive.event(input.update)
    def _update():
        row = selected_row()
        if row is None:
            ui.notification_show("Select a group in the table first.", type="warning")
            return
        current = list(groups())
        current[row] = form_group()
        groups.set(current)

    @reactive.effect
    @reactive.event(input.remove)
    def _remove():
        row = selected_row()
        if row is None:
            ui.notification_show("Select a group in the table first.", type="warning")
            return
        current = list(groups())
        del current[row]
        groups.set(current)

    @reactive.effect
    def _fill_form():
        row = selected_row()
        if row is None:
            return
        with reactive.isolate():
            current = groups()
        if row >= len(current):
            return
        group = current[row]
        ui.update_text("label", value=group.label)
        ui.update_text("channels", value=group.spec)
        ui.update_select("type", selected=group.type)
        ui.update_select("hemisphere", selected=group.hemisphere)

    # ---- table and validation ------------------------------------------
    @reactive.calc
    def built():
        current = groups()
        if not current:
            return None, "Add at least one group."
        catalog = prototype_catalog()
        try:
            return build_plan(current, {k: v["n_channels"] for k, v in catalog.items()}), None
        except PlanError as e:
            return None, str(e)

    @render.data_frame
    def groups_table():
        current = groups()
        plan, _ = built()
        numbered = {g.label: g for g in (plan or [])}
        rows = []
        for g in current:
            b = numbered.get(g.label)
            rows.append({
                "Label": g.label, "Channels": g.spec, "Type": g.type, "Hemisphere": g.hemisphere,
                "Resolved": b.summary() if b is not None else "",
            })
        df = pd.DataFrame(rows, columns=["Label", "Channels", "Type", "Hemisphere", "Resolved"])
        return render.DataGrid(df, selection_mode="row", width="100%")

    @render.ui
    def validation():
        plan, error = built()
        if error:
            return ui.div(*[ui.div(line) for line in error.splitlines()], class_="alert alert-danger py-2 mt-2")
        n = sum(len(g.channels) for g in plan)
        return ui.div("{} groups, {} contacts.".format(len(plan), n), class_="text-success mt-2")

    # ---- import / export ------------------------------------------------
    @reactive.effect
    @reactive.event(input.import_csv)
    def _import():
        files = input.import_csv()
        if not files:
            return
        try:
            with open(files[0]["datapath"], "r", encoding="utf-8-sig") as f:
                imported = read_plan_csv(io.StringIO(f.read()))
        except Exception as e:
            ui.notification_show("Could not read the CSV: {}".format(e), type="error")
            return
        if not imported:
            ui.notification_show("The CSV has no groups.", type="warning")
            return
        groups.set(imported)
        ui.notification_show("Imported {} groups.".format(len(imported)))

    @_download(filename="electrode_plan.csv")
    def export_csv():
        yield plan_to_csv(groups())

    # ---- navigation -----------------------------------------------------
    @reactive.effect
    @reactive.event(input.back)
    def _back():
        on_back()

    @reactive.effect
    @reactive.event(input.start)
    def _start():
        plan, error = built()
        if error:
            ui.notification_show("Fix the plan first.", type="error")
            return
        config = state.config()
        req(config)
        table = ct.plan_table(plan, config["subject"])
        previous = state.table() if state.table() is not None else state.existing()
        table, notes = ct.merge_existing(table, previous)
        out_dir = config["out_dir"]
        unsaved = os.path.join(out_dir, "electrodes_unsaved.csv")
        if notes:
            backup = ct.backup_file(unsaved)
            ui.modal_show(ui.modal(
                ui.p("These localized contacts do not match the new plan and were dropped:"),
                ui.tags.ul(*[ui.tags.li(n) for n in notes]),
                ui.p("A copy of the previous work was saved as {}.".format(backup)) if backup else None,
                title="Plan changed", easy_close=True,
            ))
        try:
            with open(os.path.join(out_dir, "electrode_plan.csv"), "w") as f:
                f.write(plan_to_csv(groups()))
            ct.write_csv(table, unsaved)
        except OSError as e:
            ui.notification_show("Could not write to {}: {}".format(out_dir, e), type="error")
            return
        state.plan.set(plan)
        state.table.set(table)
        on_start()
