"""Start screen: subject, FreeSurfer folder, coregistration pipeline, files (Shiny module)."""

import os
import re
import traceback

from shiny import module, reactive, render, ui

from . import pipelines
from .pathchooser import path_input_server, path_input_ui

IMAGE_PATTERNS = (".nii", ".nii.gz", ".mgz", ".img", ".hdr")
TRANSFORM_PATTERNS = (".txt", ".mat", ".tfm", ".xfm")


@module.ui
def start_ui(prefill: dict):
    prefill = prefill or {}
    return ui.div(
        ui.h3("Electrode localization"),
        ui.p("Choose the subject and the coregistration results. YAEL does not run any image "
             "pipeline; it reads what your pipeline produced.", class_="text-muted"),
        ui.layout_columns(
            ui.card(
                ui.card_header("Subject"),
                ui.input_text("subject", "Subject code", value=prefill.get("subject", "")),
                path_input_ui("fs_dir", "FreeSurfer subject folder (with mri/ and surf/)",
                              value=prefill.get("fs_dir", "")),
                path_input_ui("out_dir", "Output folder (electrodes.csv is saved here)",
                              value=prefill.get("out", "")),
                ui.output_ui("fs_warnings"),
            ),
            ui.card(
                ui.card_header("Coregistration"),
                ui.input_select("pipeline", "Pipeline", choices=pipelines.pipeline_choices(),
                                selected=prefill.get("pipeline", "rave")),
                ui.output_text("pipeline_help"),
                ui.panel_conditional(
                    "input.pipeline !== 'none'",
                    path_input_ui("ct", "CT", value=prefill.get("ct", "")),
                ),
                ui.panel_conditional(
                    "['rave', 'fsl', 'ants'].includes(input.pipeline)",
                    path_input_ui("transform", "Transform", value=prefill.get("transform", "")),
                ),
                ui.panel_conditional(
                    "input.pipeline === 'rave'",
                    ui.input_select("rave_space", "Transform type",
                                    choices={"auto": "From the file name", **pipelines.SPACE_LABELS},
                                    selected="auto"),
                ),
                ui.output_ui("mri_ui"),
                ui.panel_conditional(
                    "input.pipeline === 'ants'",
                    ui.input_checkbox("ct_fixed", "The CT was the fixed image", value=False),
                ),
            ),
            col_widths=(6, 6),
        ),
        ui.output_ui("errors"),
        ui.input_action_button("load", "Load subject", class_="btn-primary btn-lg"),
        class_="yael-start p-3",
    )


@module.server
def start_server(input, output, session, state, root: str, prefill: dict, on_loaded):
    """`on_loaded()` is called after the brain is built (to switch screens)."""
    prefill = prefill or {}
    fs_dir = path_input_server("fs_dir", root=root, mode="dir", title="FreeSurfer subject folder")
    out_dir = path_input_server("out_dir", root=root, mode="dir", title="Output folder",
                                start=lambda: os.path.dirname(fs_dir() or "") or None,
                                default=lambda: pipelines.default_output_dir(fs_dir()))
    ct = path_input_server("ct", root=root, mode="file", patterns=IMAGE_PATTERNS, title="CT image",
                           start=lambda: fs_dir())
    transform = path_input_server("transform", root=root, mode="file", patterns=TRANSFORM_PATTERNS,
                                  title="Transform file", start=lambda: ct())
    mri = path_input_server("mri", root=root, mode="file", patterns=IMAGE_PATTERNS,
                            title="MRI used as the flirt reference", start=lambda: ct())
    error_list = reactive.value([])

    @render.text
    def pipeline_help():
        return pipelines.PIPELINES[input.pipeline()]["help"]

    @reactive.calc
    def space():
        if input.pipeline() == "rave":
            chosen = input.rave_space()
            return pipelines.infer_rave_space(transform()) if chosen == "auto" else chosen
        return pipelines.PIPELINES[input.pipeline()]["space"]

    @render.ui
    def mri_ui():
        if "mri" not in pipelines.visible_fields(input.pipeline(), space()):
            return None
        with reactive.isolate():
            value = mri() or prefill.get("mri", "")
        return path_input_ui("mri", "MRI given to flirt -ref", value=value)

    @render.ui
    def fs_warnings():
        folder = fs_dir()
        if not folder or pipelines.check_freesurfer_dir(folder):
            return None
        missing = pipelines.missing_optional_files(folder)
        if not missing:
            return None
        return ui.div(
            "Optional files missing: {}. Without pial-outer-smoothed, ECoG contacts are not "
            "corrected for brain shift; without the atlases, contacts get fewer anatomical "
            "labels.".format(", ".join(missing)),
            class_="alert alert-warning small",
        )

    @render.ui
    def errors():
        items = error_list()
        if not items:
            return None
        return ui.div(ui.tags.ul(*[ui.tags.li(e) for e in items]), class_="alert alert-danger")

    @reactive.effect
    @reactive.event(input.load)
    def _load():
        problems = []
        subject = (input.subject() or "").strip()
        if not subject:
            problems.append("Enter the subject code.")
        elif not re.match(r"^[A-Za-z0-9_.\-]+$", subject):
            problems.append("The subject code may only contain letters, digits, '_', '.' or '-'.")
        folder = fs_dir()
        problems.extend(pipelines.check_freesurfer_dir(folder))
        resolved = pipelines.resolve_inputs(
            input.pipeline(), ct=ct(), mri=mri(), transform=transform(),
            space=None if input.pipeline() != "rave" or input.rave_space() == "auto" else input.rave_space(),
            ct_is_fixed=bool(input.ct_fixed()),
        )
        problems.extend(resolved.get("errors", []))
        output_folder = (out_dir() or "").strip()
        if not output_folder:
            problems.append("Choose the output folder.")
        for path in (folder, output_folder, resolved.get("ct"), resolved.get("mri"), resolved.get("transform")):
            if path and not _within(path, root):
                problems.append("{} is outside the allowed folder {}.".format(path, root))
        if problems:
            error_list.set(problems)
            return
        error_list.set([])
        output_folder = os.path.abspath(os.path.expanduser(output_folder))
        try:
            os.makedirs(output_folder, exist_ok=True)
            if not os.access(output_folder, os.W_OK):
                raise PermissionError("The output folder is not writable: {}".format(output_folder))
            with ui.Progress(min=0, max=3) as progress:
                progress.set(1, message="Reading the FreeSurfer subject...")
                from ...core import Brain
                brain = Brain(subject, os.path.abspath(os.path.expanduser(folder)))
                progress.set(2, message="Loading surfaces, atlases and CT...")
                brain.localize(ct=resolved["ct"], space=resolved["space"], transform=resolved["transform"],
                               mri=resolved["mri"], invert=resolved["invert"])
                progress.set(3, message="Done")
        except Exception as e:  # show any failure to the user
            error_list.set(["Could not load the subject: {}".format(e)])
            traceback.print_exc()
            return
        state.config.set({
            "subject": subject,
            "fs_dir": os.path.abspath(os.path.expanduser(folder)),
            "out_dir": output_folder,
            "pipeline": input.pipeline(),
            "inputs": resolved,
            "has_ct": resolved["ct"] is not None,
        })
        state.brain.set(brain)
        on_loaded()


def _within(path, root):
    from .pathchooser import within_root
    return within_root(path, root)
