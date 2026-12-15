"""YAEL: electrode localization app built on Shiny for Python and threebrainpy.

Run it with ``python -m threebrainpy.apps.yael`` or, from Python::

    from threebrainpy.apps.yael import launch
    launch(subject="sub01", fs_dir="/data/sub01/fs", pipeline="rave",
           ct="/data/sub01/coregistration/CT_RAW.nii.gz",
           transform="/data/sub01/coregistration/CT_IJK_to_MR_RAS.txt")

The app needs the optional extra: ``pip install "threebrainpy[shiny]"``.
The pure-logic modules (`plan`, `contacts`, `pipelines`, `devices`) import
without shiny; `launch` and `create_app` are loaded on first use.
"""

__all__ = ["launch", "create_app"]


def __getattr__(name):
    if name == "create_app":
        from .app import create_app
        return create_app
    if name == "launch":
        from .app import launch
        return launch
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
