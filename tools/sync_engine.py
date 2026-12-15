#!/usr/bin/env python3
"""Vendor the three-brain-js engine from npm into threebrainpy.

Usage:
    python tools/sync_engine.py 1.4.1            # download, verify, replace the vendored files
    python tools/sync_engine.py 1.4.1 --dest DIR # also copy the runtime files into DIR
    python tools/sync_engine.py --check          # verify vendored files against ENGINE.json

The package copy and the docs showcase copy are updated together:
    python tools/sync_engine.py 1.4.1 \
        --dest docs/showcase-viewer/showcase-viewer/lib/three-brain-1.0.0

A release whose bundle was built before its version bump reports the older
version (npm 1.4.0 reports 1.3.1). Vendor such a release with
`--accept-bundle-version <reported version>`.

The script downloads `@rave-ieeg/three-brain@<version>` from the npm registry,
checks the tarball against the registry's sha512 integrity (and a pinned value
for known versions), extracts only the runtime files from `package/dist/`, and
checks that the bundle reports the requested version. Source maps are not
vendored. `ENGINE.json` records the version, the tarball and a sha256 per file.

Only the Python standard library is used. This script is not shipped with the
package.
"""

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import urllib.request

PACKAGE = "@rave-ieeg/three-brain"
REGISTRY = "https://registry.npmjs.org"
USER_AGENT = "threebrainpy-sync"

# Integrity values checked in addition to the registry metadata
PINNED_INTEGRITY = {
    "1.4.0": "sha512-pNkmyOv9WX1Zx0EQmt4Hv0zAyn8X094NBbZYYxqlKUaV3GhnDI6ZQn7iylxZHNGBzWW8KvIukiwwncnr8tk6gA==",
    "1.4.1": "sha512-TPcdSUdpCVnoZq6WYD2bvmSQghK89pd0pyD3S69YZAFj+DCQHvuxizqXrAPkCDhFn+OVEdiEiukg8gUccUIdLA==",
}

# Runtime files taken from `package/dist/` (source maps are left out)
RUNTIME_FILES = (
    "threebrain-main.js",
    "threebrain-worker.js",
    "threebrain-main.js.LICENSE.txt",
    "threebrain-worker.js.LICENSE.txt",
    "threebrain.js.LICENSE.txt",
    "manifest.json",
)
REQUIRED_FILES = ("threebrain-main.js", "threebrain-worker.js")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGET = os.path.join(REPO_ROOT, "threebrainpy", "templates", "lib", "three-brain-1.0.0")
ENGINE_JSON = "ENGINE.json"
VERSION_PATTERN = re.compile(rb'version:"([^"]+)",buildTime:"')


def http_get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def verify_integrity(data, integrity):
    algorithm, _, expected = integrity.partition("-")
    if algorithm not in ("sha512", "sha384", "sha256", "sha1"):
        raise ValueError("Unsupported integrity algorithm: " + algorithm)
    digest = base64.b64encode(hashlib.new(algorithm, data).digest()).decode("ascii")
    if digest != expected:
        raise ValueError("Tarball integrity mismatch: expected {} got {}-{}".format(
            integrity, algorithm, digest))


def bundle_versions(main_js):
    return sorted(set(v.decode("ascii", "replace") for v in VERSION_PATTERN.findall(main_js)))


def fetch_engine(version, accept_bundle_version=None):
    """Download and verify the npm tarball; return (metadata, {name: bytes}).

    `accept_bundle_version` allows a bundle whose embedded version string
    differs from the npm version (for example a dist built before the version
    bump); both versions are recorded in ENGINE.json.
    """
    meta = json.loads(http_get("{}/{}/{}".format(REGISTRY, PACKAGE, version)).decode("utf-8"))
    dist = meta.get("dist", {})
    tarball_url = dist["tarball"]
    integrity = dist.get("integrity")
    pinned = PINNED_INTEGRITY.get(version)
    if pinned and integrity != pinned:
        raise ValueError("Registry integrity {} differs from the pinned value {}".format(integrity, pinned))
    data = http_get(tarball_url)
    if integrity:
        verify_integrity(data, integrity)
    elif dist.get("shasum"):
        if hashlib.sha1(data).hexdigest() != dist["shasum"]:
            raise ValueError("Tarball shasum mismatch")
    else:
        raise ValueError("The registry gives no checksum for this tarball")

    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for name in RUNTIME_FILES:
            try:
                member = archive.getmember("package/dist/" + name)
            except KeyError:
                continue
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            files[name] = handle.read()
    for name in REQUIRED_FILES:
        if name not in files:
            raise ValueError("The tarball has no package/dist/" + name)

    found = bundle_versions(files["threebrain-main.js"])
    expected = accept_bundle_version or version
    if found != [expected]:
        raise ValueError(
            "threebrain-main.js reports version(s) {}, expected {}. If the npm release is known to "
            "ship a bundle built before its version bump, rerun with --accept-bundle-version {}".format(
                found, expected, found[0] if found else "<version>"))

    info = {
        "package": PACKAGE,
        "version": version,
        "bundle_version": found[0],
        "tarball": tarball_url,
        "integrity": integrity,
        "synced_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": {name: sha256_hex(content) for name, content in sorted(files.items())},
    }
    return info, files


def write_engine(target, info, files):
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(target):
        path = os.path.join(target, name)
        if os.path.isfile(path) and name not in files and name != ENGINE_JSON and not name.startswith("."):
            os.remove(path)
    for name, content in files.items():
        with open(os.path.join(target, name), "wb") as f:
            f.write(content)
    with open(os.path.join(target, ENGINE_JSON), "w", encoding="ascii") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")


def check_engine(target):
    """Return a list of inconsistencies between the vendored files and ENGINE.json."""
    issues = []
    info_path = os.path.join(target, ENGINE_JSON)
    if not os.path.isfile(info_path):
        return ["{} is missing".format(info_path)]
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    recorded = info.get("files", {})
    for name, expected in sorted(recorded.items()):
        path = os.path.join(target, name)
        if not os.path.isfile(path):
            issues.append("missing file: {}".format(name))
            continue
        with open(path, "rb") as f:
            content = f.read()
        if sha256_hex(content) != expected:
            issues.append("checksum differs from ENGINE.json: {}".format(name))
        if name == "threebrain-main.js":
            found = bundle_versions(content)
            recorded_version = info.get("bundle_version", info.get("version"))
            if found != [recorded_version]:
                issues.append("threebrain-main.js reports version(s) {}, ENGINE.json says {}".format(
                    found, recorded_version))
    for name in sorted(os.listdir(target)):
        path = os.path.join(target, name)
        if os.path.isfile(path) and name != ENGINE_JSON and not name.startswith(".") and name not in recorded:
            issues.append("file not recorded in ENGINE.json: {}".format(name))
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", help="engine version on npm, e.g. 1.4.0")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="vendored engine folder")
    parser.add_argument("--dest", action="append", default=[],
                        help="extra folder to receive a copy of the runtime files (repeatable)")
    parser.add_argument("--accept-bundle-version", default=None,
                        help="accept this version string inside the bundle when it differs from the npm version")
    parser.add_argument("--check", action="store_true",
                        help="verify the vendored files against ENGINE.json; change nothing")
    args = parser.parse_args(argv)

    if args.check:
        issues = check_engine(args.target)
        if issues:
            print("Vendored engine is inconsistent with ENGINE.json:")
            for issue in issues:
                print("  - " + issue)
            return 1
        print("Vendored engine matches ENGINE.json.")
        return 0

    if not args.version:
        parser.error("a version is required unless --check is given")

    info, files = fetch_engine(args.version, accept_bundle_version=args.accept_bundle_version)
    write_engine(args.target, info, files)
    print("Vendored {}@{} into {}".format(PACKAGE, args.version, args.target))
    for dest in args.dest:
        write_engine(dest, info, files)
        print("Copied runtime files into {}".format(dest))
    for name, digest in sorted(info["files"].items()):
        print("  {}  {}".format(digest[:16], name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
