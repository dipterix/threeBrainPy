"""Shiny for Python components and apps for threebrainpy.

Everything here needs the optional extra: ``pip install "threebrainpy[shiny]"``.

Use the viewer in your own Shiny app::

    from shiny import App, ui
    from threebrainpy.apps import output_brain, render_brain, BrainProxy

The YAEL electrode localization app lives in :mod:`threebrainpy.apps.yael`
(``python -m threebrainpy.apps.yael``).

The names are loaded lazily, so pure-logic modules below this package (for
example ``threebrainpy.apps.yael.plan``) import without shiny installed.
"""

__all__ = ["output_brain", "render_brain", "BrainProxy", "require_shiny"]

INSTALL_HINT = 'Shiny for Python is required: pip install "threebrainpy[shiny]"'


def require_shiny():
    """Import shiny or raise ImportError with the install hint."""
    try:
        import shiny  # noqa: F401
    except ImportError:
        raise ImportError(INSTALL_HINT) from None
    return shiny


def __getattr__(name):
    if name in ("output_brain", "render_brain"):
        require_shiny()
        from . import _render
        return getattr(_render, name)
    if name == "BrainProxy":
        require_shiny()
        from ._proxy import BrainProxy
        return BrainProxy
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
