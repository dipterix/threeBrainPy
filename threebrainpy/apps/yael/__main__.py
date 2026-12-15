"""Command line: ``python -m threebrainpy.apps.yael [options]``."""

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m threebrainpy.apps.yael",
        description="YAEL electrode localization app (needs: pip install \"threebrainpy[shiny]\").",
    )
    parser.add_argument("--subject", help="subject code")
    parser.add_argument("--fs-dir", help="FreeSurfer subject folder (with mri/ and surf/)")
    parser.add_argument("--pipeline", choices=["rave", "spm", "ielvis", "fsl", "ants", "none"],
                        help="how the CT was coregistered to the T1")
    parser.add_argument("--ct", help="CT image")
    parser.add_argument("--mri", help="MRI used as the registration reference (FSL)")
    parser.add_argument("--transform", help="CT-to-MRI transform file")
    parser.add_argument("--out", help="output folder (default: <FreeSurfer parent>/electrode_localization)")
    parser.add_argument("--root", help="paths must lie in this folder (default: home)")
    parser.add_argument("--host", default="127.0.0.1", help="host to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="port (default: a free port)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from .app import launch
    except ImportError as e:
        print(e, file=sys.stderr)
        return 1
    launch(subject=args.subject, fs_dir=args.fs_dir, pipeline=args.pipeline, ct=args.ct, mri=args.mri,
           transform=args.transform, out=args.out, root=args.root, host=args.host, port=args.port,
           launch_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
