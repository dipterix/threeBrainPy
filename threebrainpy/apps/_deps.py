"""HTML dependencies for the threebrainpy Shiny output (requires shiny)."""

import atexit
import os
import shutil
import tempfile

from htmltools import HTMLDependency

from .._version import __version__
from ..templates import ENGINE_FOLDER, ENGINE_VERSION, template_path

DATA_DEP_NAME = "threebrainpy-data"
DATA_DEP_VERSION = "0"

_data_root = None


def data_root():
    """Folder (one per process) holding the viewer data of every session.

    It is served at ``lib/threebrainpy-data-0/``; each render writes into an
    unguessable sub-folder that is removed when the session ends.
    """
    global _data_root
    if _data_root is None:
        _data_root = os.path.realpath(tempfile.mkdtemp(prefix="threebrainpy-shiny-"))
        atexit.register(shutil.rmtree, _data_root, True)
    return _data_root


def data_url(*parts):
    """Page-relative URL of a path under the data root."""
    return "/".join(["lib", "{}-{}".format(DATA_DEP_NAME, DATA_DEP_VERSION)] + [p for p in parts if p])


def engine_url(*parts):
    """Page-relative URL of a file of the engine dependency."""
    return "/".join(["lib", "three-brain-{}".format(ENGINE_VERSION)] + [p for p in parts if p])


def engine_dependency():
    return HTMLDependency(
        "three-brain", ENGINE_VERSION,
        source={"subdir": template_path("lib/{}".format(ENGINE_FOLDER))},
        script={"src": "threebrain-main.js"},
        all_files=True,
    )


def binding_dependency():
    return HTMLDependency(
        "threebrainpy-shiny", __version__,
        source={"subdir": os.path.join(os.path.dirname(os.path.abspath(__file__)), "www")},
        script={"src": "threebrainpy-shiny.js"},
        stylesheet={"href": "threebrainpy-shiny.css"},
    )


def data_dependency():
    return HTMLDependency(
        DATA_DEP_NAME, DATA_DEP_VERSION,
        source={"subdir": data_root()},
        all_files=True,
    )


def brain_dependencies():
    """Engine first, then the binding, then the data root."""
    return [engine_dependency(), binding_dependency(), data_dependency()]
