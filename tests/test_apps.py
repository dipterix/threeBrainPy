"""threebrainpy.apps: shiny stays optional; viewer protocol of the Shiny components."""

import asyncio
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HINT = 'pip install "threebrainpy[shiny]"'
BLOCK_SHINY = "import sys\nsys.modules['shiny'] = None\n"


def run_without_shiny(code):
    return subprocess.run([sys.executable, "-c", BLOCK_SHINY + code], capture_output=True, text=True,
                          cwd=ROOT, timeout=120)


def test_package_and_pure_modules_import_without_shiny():
    result = run_without_shiny(
        "import threebrainpy, threebrainpy.apps, threebrainpy.apps.yael\n"
        "import threebrainpy.apps.yael.plan, threebrainpy.apps.yael.contacts\n"
        "import threebrainpy.apps.yael.pipelines, threebrainpy.apps.yael.devices\n"
        "print('ok')\n")
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_shiny_components_raise_the_install_hint():
    result = run_without_shiny(
        "import threebrainpy.apps as apps\n"
        "for name in ('output_brain', 'render_brain', 'BrainProxy'):\n"
        "    try:\n"
        "        getattr(apps, name)\n"
        "    except ImportError as e:\n"
        "        print(name, e)\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout.count(HINT) == 3


def test_cli_exits_with_the_install_hint():
    result = run_without_shiny(
        "import runpy\nsys.argv = ['yael', '--no-browser']\n"
        "runpy.run_module('threebrainpy.apps.yael', run_name='__main__')\n")
    assert result.returncode == 1
    assert HINT in result.stderr


def test_importing_the_package_does_not_import_shiny():
    result = subprocess.run([sys.executable, "-c", "import sys, threebrainpy, threebrainpy.apps.yael.plan; "
                             "print('shiny' in sys.modules)"], capture_output=True, text=True, cwd=ROOT,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


# ---- with shiny ----------------------------------------------------------------
class FakeSession(object):
    """Just enough of a Shiny session for BrainProxy."""

    def __init__(self, inputs=None):
        self.sent = []
        self.input = {k: (lambda v=v: v) for k, v in (inputs or {}).items()}

    def ns(self, id):
        return "mod-" + id

    async def send_custom_message(self, type, message):
        self.sent.append((type, message))


def test_output_brain_markup_and_dependencies():
    pytest.importorskip("shiny")
    from threebrainpy.apps import output_brain
    tag = output_brain("viewer", height="400px")
    html = str(tag)
    assert 'id="viewer"' in html and 'class="threebrainpy-output"' in html and "height:400px" in html
    names = {d.name for d in tag.get_dependencies()}
    assert {"three-brain", "threebrainpy-shiny", "threebrainpy-data"} <= names


def test_proxy_commands_use_the_engine_messages():
    pytest.importorskip("shiny")
    from threebrainpy.apps import BrainProxy
    session = FakeSession()
    proxy = BrainProxy("viewer", session=session)
    m44 = np.arange(16.0).reshape(4, 4)
    asyncio.run(proxy.set_matrix_world("S, Prototype - X", m44))
    asyncio.run(proxy.refresh_localization_table())
    asyncio.run(proxy.set_controllers({"Edit Mode": "MRI slice"}))
    channel = "threeBrain-RtoJS-mod-viewer"
    assert session.sent[0] == (channel, {"name": "set_matrix_world", "value": {
        "instanceName": "S, Prototype - X", "matrix": [float(v) for v in range(16)], "byrow": True}})
    assert session.sent[1] == (channel, {"name": "set_localization_electrode", "value": {
        "which": -1, "params": {}, "update_shiny": True}})
    assert session.sent[2] == (channel, {"name": "controllers", "value": {"Edit Mode": "MRI slice"}})


def test_proxy_reads_the_localization_table():
    pytest.importorskip("shiny")
    from threebrainpy.apps import BrainProxy
    rows = [{"Coord_x": 1.0, "Coord_y": 2.0, "Coord_z": 3.0, "LocalizationOrder": 1}]
    session = FakeSession({"viewer_localization_table": json.dumps(rows)})
    table = BrainProxy("viewer", session=session).localization_table()
    assert table.to_dict("records") == rows


def test_yael_app_builds():
    pytest.importorskip("shiny")
    from threebrainpy.apps.yael import create_app
    app = create_app({"subject": "SYN01", "pipeline": "none", "ignored": 1}, root=ROOT)
    assert app is not None


def run_session(app, inputs, timeout=20.0):
    """Run one session of `app` the way a browser does, without a browser.

    Sends the input values in the `init` message, waits until the first cycle's
    outputs are sent (or the server closes the session), then disconnects.
    Returns the messages the server sent and whether the server closed the
    session (it does on an unhandled error).
    """
    from shiny._connection import MockConnection

    class RecordingConnection(MockConnection):
        def __init__(self):
            super().__init__()
            self.sent = []
            self.closed = False

        async def send(self, message):
            self.sent.append(json.loads(message))

        async def close(self, code, reason):
            self.closed = True

    def settled(sent):
        idle = [k for k, m in enumerate(sent) if m.get("busy") == "idle"]
        return bool(idle) and any("inputMessages" in m for m in sent[idle[0] + 1:])

    async def main():
        conn = RecordingConnection()
        task = asyncio.ensure_future(app._create_session(conn)._run())
        conn.cause_receive(json.dumps({"method": "init", "data": inputs}))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not conn.closed and not settled(conn.sent) and loop.time() < deadline:
            await asyncio.sleep(0.02)
        closed = conn.closed
        conn.cause_disconnect()
        await asyncio.wait_for(task, timeout)
        return conn.sent, closed

    return asyncio.run(main())


def test_yael_start_screen_fills_the_default_output_folder(fs_subject):
    # With a FreeSurfer folder but no output folder (`--fs-dir` without `--out`,
    # or a folder typed first), the start screen used to end the session with
    # "The string 'out_dir-path' is not a valid id".
    pytest.importorskip("shiny")
    from threebrainpy.apps.yael import create_app
    app = create_app(root=os.path.dirname(fs_subject))
    sent, closed = run_session(app, {
        "start-subject": "SYN01",
        "start-pipeline": "none",
        "start-fs_dir-path": fs_subject,
        "start-out_dir-path": "",
    })
    assert not closed, "the server ended the session"
    updates = [m for message in sent for m in message.get("inputMessages", [])]
    expected = os.path.join(os.path.dirname(fs_subject), "electrode_localization")
    assert {"id": "start-out_dir-path", "message": {"value": expected}} in updates
