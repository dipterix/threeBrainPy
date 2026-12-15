"""The YAEL electrode localization app (Shiny for Python).

Screens: start (subject, FreeSurfer folder, pipeline and its files) -> plan
(electrode groups) -> localize (viewer). ``create_app()`` returns the Shiny
`App`; the module-level ``app`` serves
``shiny run threebrainpy.apps.yael.app:app``.
"""

import os
from typing import Optional

from .. import require_shiny

require_shiny()

from shiny import App, reactive, ui  # noqa: E402

from .screen_localize import localize_server, localize_ui  # noqa: E402
from .screen_plan import plan_server, plan_ui  # noqa: E402
from .screen_start import start_server, start_ui  # noqa: E402

TITLE = "YAEL electrode localization"
PREFILL_KEYS = ("subject", "fs_dir", "pipeline", "ct", "mri", "transform", "out")


class AppState(object):
    """Reactive values the screens share (one instance per browser session).

    - `config`: the loaded subject (`subject`, `fs_dir`, `out_dir`, `pipeline`,
      `inputs`, `has_ct`), set by the start screen.
    - `brain`: the `threebrainpy.core.Brain` configured for localization.
    - `plan_groups`: the groups edited on the plan screen.
    - `existing`: a table found in the output folder (resume).
    - `plan`: the built plan (list of `PlanGroup`), set when localizing starts.
    - `table`: the contact table (one row per channel), see `contacts`.
    """

    def __init__(self) -> None:
        self.config = reactive.value(None)
        self.brain = reactive.value(None)
        self.plan_groups = reactive.value([])
        self.existing = reactive.value(None)
        self.plan = reactive.value(None)
        self.table = reactive.value(None)


def create_app(prefill: Optional[dict] = None, root: Optional[str] = None) -> App:
    """Create the app.

    Args:
        prefill: Start-screen values: `subject`, `fs_dir`, `pipeline` (rave,
            spm, ielvis, fsl, ants, none), `ct`, `mri`, `transform`, `out`.
        root: The folder that paths must lie in (path chooser and typed
            paths); default is the home folder.
    """
    prefill = {k: v for k, v in dict(prefill or {}).items() if k in PREFILL_KEYS and v is not None}
    root = os.path.abspath(os.path.expanduser(root or "~"))

    app_ui = ui.page_fillable(
        ui.navset_hidden(
            ui.nav_panel(None, start_ui("start", prefill), value="start"),
            ui.nav_panel(None, plan_ui("plan"), value="plan"),
            ui.nav_panel(None, localize_ui("localize"), value="localize"),
            id="screen",
        ),
        title=TITLE,
        padding="0.75rem",
    )

    def server(input, output, session):
        state = AppState()

        def goto(screen):
            # the root session: called from inside modules, whose ids are namespaced
            ui.update_navset("screen", selected=screen, session=session)

        start_server("start", state, root, prefill, on_loaded=lambda: goto("plan"))
        plan_server("plan", state, on_back=lambda: goto("start"), on_start=lambda: goto("localize"))
        localize_server("localize", state, on_back=lambda: goto("plan"))

    return App(app_ui, server)


def launch(subject: Optional[str] = None, fs_dir: Optional[str] = None, pipeline: Optional[str] = None,
           ct: Optional[str] = None, mri: Optional[str] = None, transform: Optional[str] = None,
           out: Optional[str] = None, root: Optional[str] = None, host: str = "127.0.0.1",
           port: int = 0, launch_browser: bool = True) -> None:
    """Run the app (blocks until stopped) and open it in the browser.

    The arguments prefill the start screen; see `create_app`. `port=0`
    picks a free port.
    """
    from shiny import run_app
    prefill = dict(subject=subject, fs_dir=fs_dir, pipeline=pipeline, ct=ct, mri=mri,
                   transform=transform, out=out)
    run_app(create_app(prefill, root=root), host=host, port=port, launch_browser=launch_browser)


app = create_app()
