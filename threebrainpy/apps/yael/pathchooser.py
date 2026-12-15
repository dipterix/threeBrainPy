"""Server-side file and folder chooser (Shiny module).

The user types a path or browses the server's file system in a modal. Paths
are confined to a root folder (`--root`, default: the home folder), and hidden
files are not listed. On a local computer the "server" is the user's machine.
"""

import os
from typing import Callable, Optional, Sequence

from shiny import module, reactive, render, ui
from shiny.types import SilentException

MAX_ENTRIES = 2000


def within_root(path: str, root: str) -> bool:
    """Whether `path` is inside `root` (after resolving links)."""
    try:
        path = os.path.realpath(os.path.expanduser(path))
        root = os.path.realpath(os.path.expanduser(root))
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _matches(name: str, patterns: Optional[Sequence[str]]) -> bool:
    if not patterns:
        return True
    lower = name.lower()
    return any(lower.endswith(p.lower()) for p in patterns)


def list_folder(folder: str, mode: str = "file", patterns: Optional[Sequence[str]] = None):
    """Entries of a folder as `(label, path, is_dir)`, folders first, hidden ones skipped."""
    dirs, files = [], []
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir:
                    dirs.append((entry.name + "/", entry.path, True))
                elif mode == "file" and _matches(entry.name, patterns):
                    files.append((entry.name, entry.path, False))
                if len(dirs) + len(files) >= MAX_ENTRIES:
                    break
    except OSError:
        pass
    return sorted(dirs, key=lambda x: x[0].lower()) + sorted(files, key=lambda x: x[0].lower())


@module.ui
def path_input_ui(label: str, value: str = "", placeholder: str = ""):
    return ui.div(
        ui.tags.label(label, class_="form-label", **{"for": module.resolve_id("path")}),
        ui.div(
            ui.tags.input(id=module.resolve_id("path"), type="text", value=value or "",
                          class_="form-control shiny-input-text", placeholder=placeholder),
            ui.input_action_button("browse", "Browse", class_="btn-outline-secondary"),
            class_="input-group",
        ),
        class_="mb-3 yael-path-input",
    )


@module.server
def path_input_server(input, output, session, root: str, mode: str = "file",
                      patterns: Optional[Sequence[str]] = None, title: str = "Choose a file",
                      start: Optional[Callable[[], Optional[str]]] = None,
                      default: Optional[Callable[[], Optional[str]]] = None):
    """Returns a reactive calc giving the current path ('' when empty).

    `start()` gives the folder the chooser opens in when the field is empty;
    `default()` (reactive) fills the field while it is empty.
    """
    root = os.path.realpath(os.path.expanduser(root or "~"))
    folder = reactive.value(root)

    @reactive.calc
    def current():
        try:
            value = input.path()
        except SilentException:  # the input is not rendered (e.g. a field the pipeline hides)
            value = None
        return (value or "").strip()

    if default is not None:
        @reactive.effect
        def _fill_default():
            # updated here, inside the module: "path" is namespaced by Shiny
            value = default() or ""
            if value and not current():
                ui.update_text("path", value=value)

    def start_folder():
        candidates = [current()]
        if start is not None:
            candidates.append(start() or "")
        for candidate in candidates:
            if not candidate:
                continue
            candidate = os.path.expanduser(candidate)
            if os.path.isfile(candidate):
                candidate = os.path.dirname(candidate)
            if os.path.isdir(candidate) and within_root(candidate, root):
                return os.path.realpath(candidate)
        return root

    @reactive.effect
    @reactive.event(input.browse)
    def _open():
        folder.set(start_folder())
        footer = [ui.modal_button("Cancel")]
        if mode == "dir":
            footer.insert(0, ui.input_action_button("use_folder", "Use this folder", class_="btn-primary"))
        ui.modal_show(ui.modal(
            ui.output_text("where"),
            ui.output_ui("listing"),
            ui.tags.small("Click a folder to open it{}.".format("" if mode == "dir" else ", a file to choose it")),
            title=title, footer=footer, easy_close=True, size="l",
        ))

    @render.text
    def where():
        return folder()

    @render.ui
    def listing():
        here = folder()
        choices = {}
        if os.path.realpath(here) != root:
            choices[os.path.dirname(here)] = "../"
        for label, path, _ in list_folder(here, mode=mode, patterns=patterns):
            choices[path] = label
        # multiple=True so nothing is pre-selected (a single select would pick "../")
        return ui.input_select("entry", None, choices=choices, selected=[], multiple=True,
                               selectize=False, size=16, width="100%")

    @reactive.effect
    @reactive.event(input.entry)
    def _pick():
        chosen = input.entry()
        if not chosen:
            return
        if isinstance(chosen, (list, tuple)):
            chosen = chosen[0]
        if not within_root(chosen, root):
            return
        if os.path.isdir(chosen):
            folder.set(os.path.realpath(chosen))
        elif mode == "file":
            ui.update_text("path", value=chosen)
            ui.modal_remove()

    @reactive.effect
    @reactive.event(input.use_folder)
    def _use_folder():
        ui.update_text("path", value=folder())
        ui.modal_remove()

    return current
