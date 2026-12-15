"""`BrainProxy`: drive a threebrainpy viewer in a Shiny for Python app (requires shiny)."""

import json
from typing import Any, Optional, Sequence

from shiny.session import Session, require_active_session
from shiny.types import SilentException

from ..utils.serializer import GeomEncoder

__all__ = ["BrainProxy"]


def _plain(value):
    """Make numpy values and other objects JSON-safe."""
    return json.loads(json.dumps(value, cls=GeomEncoder))


class BrainProxy(object):
    """
    Send commands to, and read state from, a viewer rendered with `render_brain`.

    Commands use the engine's Shiny transport, the same messages as R
    `threeBrain::brain_proxy()`: the custom message `threeBrain-RtoJS-<id>`
    with `{name, value}`. Viewer state arrives as inputs named `<id>_<name>`.

    Args:
        id: The output id (inside a module, the un-namespaced id).
        session: The Shiny session; default is the active session.

    Example:
        proxy = BrainProxy("viewer")

        @reactive.effect
        @reactive.event(input.dark)
        async def _():
            await proxy.set_background("#000000")
    """

    def __init__(self, id: str, session: Optional[Session] = None) -> None:
        self._session = require_active_session(session)
        self._id = id
        self._full_id = self._session.ns(id)

    @property
    def id(self) -> str:
        return self._full_id

    # ---- commands ------------------------------------------------------
    async def send(self, name: str, value: Any = None) -> None:
        """Send any engine command (see `drivers/ViewerDriver.js` COMMANDS)."""
        await self._session.send_custom_message(
            "threeBrain-RtoJS-{}".format(self._full_id), {"name": name, "value": _plain(value)})

    async def set_controllers(self, values: dict) -> None:
        """Set control panel values, e.g. `{"Edit Mode": "CT/volume"}`."""
        await self.send("controllers", dict(values))

    async def set_background(self, color: str) -> None:
        await self.send("background", color)

    async def set_title(self, title: str) -> None:
        await self.send("title", title)

    async def set_zoom_level(self, zoom: float) -> None:
        await self.send("zoom_level", zoom)

    async def set_camera(self, position: Sequence[float], up: Sequence[float] = (0, 0, 1)) -> None:
        await self.send("camera", {"position": list(position), "up": list(up)})

    async def set_plane(self, x: float, y: float, z: float) -> None:
        """Move the slice crosshair to a tkrRAS position (mm)."""
        await self.send("set_plane", {"x": x, "y": y, "z": z})

    async def focus_electrode(self, subject_code: str, electrode: int) -> None:
        await self.send("focused_electrode", {"subject_code": subject_code, "electrode": electrode})

    async def clear_localization(self, update_shiny: bool = True) -> None:
        """Remove every localized contact from the viewer."""
        await self.send("clear_localization", bool(update_shiny))

    async def add_localization_electrode(self, params: dict) -> None:
        """Add a localized contact (`Coord_x/y/z` in tkrRAS, `Hemisphere`, `Label`, ...),
        or a device prototype when `params["is_prototype"]` is true. The viewer
        does not report adds; call `refresh_localization_table()` afterwards."""
        await self.send("add_localization_electrode", dict(params))

    async def set_localization_electrode(self, which: int, params: Optional[dict] = None,
                                         update_shiny: bool = True) -> None:
        """Edit the localized contact whose localization order is `which` (1-based)."""
        await self.send("set_localization_electrode",
                        {"which": which, "params": dict(params or {}), "update_shiny": bool(update_shiny)})

    async def refresh_localization_table(self) -> None:
        """Ask the viewer to report `localization_table` (a no-op edit, as RAVE does)."""
        await self.set_localization_electrode(-1, {}, update_shiny=True)

    async def set_incoming_localization_hemisphere(self, hemisphere: str = "auto") -> None:
        await self.send("set_incoming_localization_hemisphere", hemisphere)

    async def set_matrix_world(self, name: str, m44) -> None:
        """Replace the transform of the viewer object `name` with a 4x4 matrix (row-major)."""
        flat = [float(x) for row in _plain(m44) for x in (row if isinstance(row, list) else [row])]
        if len(flat) != 16:
            raise ValueError("m44 must have 16 values")
        await self.send("set_matrix_world", {"instanceName": name, "matrix": flat, "byrow": True})

    async def set_text_decoration(self, id: str, text: str, position: Sequence[float],
                                  font_size: Optional[float] = None, color: Optional[str] = None,
                                  layer: Optional[int] = None) -> None:
        value = {"id": id, "text": text, "position": list(position)}
        if font_size is not None:
            value["font_size"] = font_size
        if color is not None:
            value["color"] = color
        if layer is not None:
            value["layer"] = layer
        await self.send("text_decoration_set", value)

    async def delete_text_decoration(self, id) -> None:
        await self.send("text_decoration_delete", {"id": id})

    # ---- state (reactive reads) ---------------------------------------
    def get(self, name: str, default: Any = None) -> Any:
        """Read the input `<id>_<name>` (reactive); `default` until the viewer sends it."""
        try:
            return self._session.input["{}_{}".format(self._id, name)]()
        except SilentException:
            return default

    def data_loaded(self) -> Any:
        """A time stamp set each time the viewer finishes loading data (`None` before)."""
        return self.get("data_loaded")

    def controllers(self) -> dict:
        return self.get("controllers", {}) or {}

    def mouse_clicked(self) -> Any:
        return self.get("mouse_clicked")

    def mouse_dblclicked(self) -> Any:
        return self.get("mouse_dblclicked")

    def current_subject(self) -> Any:
        return self.get("current_subject")

    def localization_add_quaternion(self) -> Any:
        """`{direction, degreeRad}` sent when the user rotates a device shaft."""
        return self.get("localization_addQuaternion")

    def localization_table(self):
        """The localized contacts as a pandas DataFrame (empty until reported)."""
        import pandas as pd
        value = self.get("localization_table")
        if value is None:
            return pd.DataFrame()
        if isinstance(value, str):
            value = json.loads(value) if value.strip() else []
        return pd.DataFrame(value)
