"""`output_brain()` and `render_brain` for Shiny for Python (requires shiny)."""

import asyncio
import functools
import json
import os
import secrets
import shutil
from typing import Optional

from htmltools import Tag, css, div
from shiny.module import resolve_id
from shiny.render.renderer import Renderer
from shiny.session import get_current_session

from ..utils.serializer import GeomEncoder
from ._deps import brain_dependencies, data_root, data_url, engine_url

__all__ = ["output_brain", "render_brain"]


def output_brain(id: str, width: str = "100%", height: str = "600px") -> Tag:
    """
    Create an output container for a threebrainpy viewer.

    Args:
        id: The output id; it must match the `render_brain` function name.
        width, height: CSS sizes of the viewer.
    Returns:
        A `div` tag carrying the engine and binding dependencies.
    """
    return div(
        *brain_dependencies(),
        id=resolve_id(id),
        class_="threebrainpy-output",
        style=css(width=width, height=height),
    )


def _to_jsonable(payload):
    return json.loads(json.dumps(payload, cls=GeomEncoder))


class render_brain(Renderer["Brain"]):
    """
    Render a `threebrainpy.core.Brain` into an `output_brain()` container.

    The decorated function returns a `Brain` (or `None` to show nothing). The
    viewer data are written into a private folder for this session, served by
    the app, and removed when the output re-renders or the session ends.

    Example:
        @render_brain
        def viewer():
            brain = Brain("N27", "/path/to/N27")
            brain.add_surfaces("pial")
            return brain
    """

    def __init__(self, _fn=None, *, width: str = "100%", height: str = "600px") -> None:
        self._width = width
        self._height = height
        self._build_dir = None
        self._cleanup_registered = False
        super().__init__(_fn)

    def auto_output_ui(self) -> Tag:
        return output_brain(self.output_id, width=self._width, height=self._height)

    def _remove_build_dir(self) -> None:
        if self._build_dir is not None:
            shutil.rmtree(self._build_dir, ignore_errors=True)
            self._build_dir = None

    async def transform(self, value) -> Optional[dict]:
        token = secrets.token_hex(16)
        build_dir = os.path.join(data_root(), token)
        settings = {
            "cache_folder": data_url(token, "lib", "threebrain_data-0") + "/",
            "worker_script": engine_url("threebrain-worker.js"),
            "lib_path": "lib/",
        }
        loop = asyncio.get_running_loop()
        build = functools.partial(value.build_data, path=build_dir, skeleton=False, **settings)
        payload = await loop.run_in_executor(None, build)
        self._remove_build_dir()
        self._build_dir = build_dir
        if not self._cleanup_registered:
            session = get_current_session()
            if session is not None:
                session.on_ended(self._remove_build_dir)
                self._cleanup_registered = True
        return _to_jsonable(payload)
