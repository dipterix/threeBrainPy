#!/usr/bin/env python3
"""Vendor the threeBrain electrode prototypes into threebrainpy.

Usage:
    python tools/sync_prototypes.py                 # sync from dipterix/threeBrain@master
    python tools/sync_prototypes.py --ref <ref>     # sync from a branch, tag or commit
    python tools/sync_prototypes.py --check         # report differences, change nothing
    python tools/sync_prototypes.py --dest DIR      # use DIR instead of threebrainpy/prototypes

The upstream R package `threeBrain` ships electrode prototypes (device
geometry such as sEEG shafts or DBS leads) as `inst/prototypes/*.json`.
Sub-folders and non-JSON files there are not vendored.

Sync mode lists the upstream folder with the GitHub contents API at the commit
that `--ref` resolves to, downloads every JSON file from
raw.githubusercontent.com, verifies each download against the git blob SHA-1
from the listing, writes the bytes verbatim into the destination, removes local
JSON files that are no longer upstream, and records the source in
`SOURCE.json` (repository, path, ref, commit, time, and one blob SHA per file).

Check mode verifies (a) that the local JSON files match `SOURCE.json`, and
(b) that `SOURCE.json` matches the current upstream listing of `--ref`. It
exits with 1 when anything differs. A network or API failure in (b) prints a
GitHub Actions warning and does not fail the check by itself.

`GITHUB_TOKEN`, when set, is sent to the GitHub API to raise the rate limit.

Only the Python standard library is used. This script is not shipped with the
package.
"""

import argparse
import datetime
import hashlib
import http.client
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = "dipterix/threeBrain"
UPSTREAM_PATH = "inst/prototypes"
API_ROOT = "https://api.github.com"
RAW_ROOT = "https://raw.githubusercontent.com"
USER_AGENT = "threebrainpy-sync"
SOURCE_JSON = "SOURCE.json"
TIMEOUT = 60

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(REPO_ROOT, "threebrainpy", "prototypes")

# Errors that mean "could not talk to GitHub" rather than "files differ"
NETWORK_ERRORS = (urllib.error.URLError, OSError, ValueError, http.client.HTTPException)


def git_blob_sha(data):
    """Return the git blob SHA-1 (hex) of `data` (bytes), as GitHub lists it."""
    header = b"blob %d\0" % len(data)
    return hashlib.sha1(header + data).hexdigest()


def is_prototype_name(name):
    """True for a file name that is vendored: ends with `.json`, any case."""
    return name.lower().endswith(".json") and name != SOURCE_JSON


def http_get(url, token=None, accept=None):
    """GET `url` and return the body as bytes (the only network access)."""
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    if token and url.startswith(API_ROOT):
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def resolve_commit(ref, token=None):
    """Resolve a branch, tag or commit `ref` to a full commit SHA."""
    url = "%s/repos/%s/commits/%s" % (API_ROOT, REPOSITORY, urllib.parse.quote(ref, safe=""))
    body = http_get(url, token=token, accept="application/vnd.github.sha")
    text = body.decode("utf-8").strip()
    if text.startswith("{"):
        text = json.loads(text).get("sha", "")
    if len(text) != 40 or any(c not in "0123456789abcdef" for c in text.lower()):
        raise ValueError("Unexpected commit SHA for ref %r: %r" % (ref, text[:80]))
    return text.lower()


def list_upstream(ref="master", token=None):
    """List the upstream prototype JSON files.

    Returns `(commit, files)`: the commit SHA that `ref` resolves to, and a
    dict `{file name: git blob SHA-1}` of the JSON files in `inst/prototypes`
    at that commit (sub-folders and other files are left out).
    """
    commit = resolve_commit(ref, token=token)
    url = "%s/repos/%s/contents/%s?ref=%s" % (API_ROOT, REPOSITORY, UPSTREAM_PATH, commit)
    entries = json.loads(http_get(url, token=token, accept="application/vnd.github+json").decode("utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Unexpected contents listing for %s@%s" % (UPSTREAM_PATH, commit))
    files = {}
    for entry in entries:
        if entry.get("type") == "file" and is_prototype_name(entry.get("name", "")):
            files[entry["name"]] = entry["sha"]
    if not files:
        raise ValueError("No prototype JSON files found upstream at %s@%s" % (UPSTREAM_PATH, commit))
    return commit, files


def download_file(commit, name, token=None):
    """Download one upstream prototype file (bytes) at `commit`."""
    url = "%s/%s/%s/%s/%s" % (RAW_ROOT, REPOSITORY, commit, UPSTREAM_PATH, urllib.parse.quote(name))
    return http_get(url)


def local_files(dest):
    """Return `{file name: git blob SHA-1}` for the vendored JSON files in `dest`."""
    files = {}
    if not os.path.isdir(dest):
        return files
    for name in sorted(os.listdir(dest)):
        path = os.path.join(dest, name)
        if is_prototype_name(name) and os.path.isfile(path):
            with open(path, "rb") as f:
                files[name] = git_blob_sha(f.read())
    return files


def read_source(dest):
    """Return the parsed `SOURCE.json` in `dest`, or None when missing."""
    path = os.path.join(dest, SOURCE_JSON)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_files(expected, actual):
    """Compare two `{name: sha}` dicts.

    Returns `(added, changed, removed)` name lists: in `actual` only, in both
    with different SHA, and in `expected` only.
    """
    added = sorted(set(actual) - set(expected))
    removed = sorted(set(expected) - set(actual))
    changed = sorted(n for n in set(expected) & set(actual) if expected[n] != actual[n])
    return added, changed, removed


def check_consistency(dest, upstream_files=None):
    """Check the vendored prototypes; return a list of issue strings (empty if OK).

    (a) local: every JSON file in `dest` must have the blob SHA recorded in
        `SOURCE.json`, and the two file sets must be equal.
    (b) upstream (only when `upstream_files` is a `{name: sha}` dict): the
        upstream listing must equal the files recorded in `SOURCE.json`.
    """
    issues = []
    try:
        source = read_source(dest)
    except ValueError as e:
        return ["local: %s is not valid JSON (%s)" % (SOURCE_JSON, e)]
    if source is None:
        return ["local: %s is missing in %s" % (SOURCE_JSON, dest)]
    recorded = source.get("files")
    if not isinstance(recorded, dict):
        return ["local: %s has no `files` record" % SOURCE_JSON]

    added, changed, removed = compare_files(recorded, local_files(dest))
    for name in added:
        issues.append("local: %s is present but not recorded in %s" % (name, SOURCE_JSON))
    for name in changed:
        issues.append("local: %s was modified (blob differs from %s)" % (name, SOURCE_JSON))
    for name in removed:
        issues.append("local: %s is recorded in %s but missing" % (name, SOURCE_JSON))

    if upstream_files is not None:
        added, changed, removed = compare_files(recorded, upstream_files)
        for name in added:
            issues.append("upstream: %s was added upstream" % name)
        for name in changed:
            issues.append("upstream: %s was changed upstream" % name)
        for name in removed:
            issues.append("upstream: %s was removed upstream" % name)
    return issues


def _write_bytes(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def sync(dest, ref="master", token=None, log=print):
    """Make `dest` an exact copy of the upstream prototypes at `ref`.

    Every file is downloaded and verified before anything is written. Files
    whose local blob already matches upstream are not downloaded again.
    Returns the dict written to `SOURCE.json`.
    """
    commit, upstream = list_upstream(ref, token=token)
    current = local_files(dest)
    downloads = {}
    for name in sorted(upstream):
        if current.get(name) == upstream[name]:
            continue
        data = download_file(commit, name, token=token)
        got = git_blob_sha(data)
        if got != upstream[name]:
            raise ValueError("Checksum mismatch for %s: listed %s, downloaded %s" % (name, upstream[name], got))
        downloads[name] = data

    os.makedirs(dest, exist_ok=True)
    for name in sorted(downloads):
        _write_bytes(os.path.join(dest, name), downloads[name])
        log("%s %s" % ("updated" if name in current else "added  ", name))
    for name in sorted(set(current) - set(upstream)):
        os.remove(os.path.join(dest, name))
        log("removed %s" % name)

    source = {
        "repository": REPOSITORY,
        "path": UPSTREAM_PATH,
        "ref": ref,
        "commit": commit,
        "synced_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": dict(sorted(upstream.items())),
    }
    text = json.dumps(source, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _write_bytes(os.path.join(dest, SOURCE_JSON), text.encode("ascii"))
    log("%d prototype(s) from %s@%s (%s) in %s" % (len(upstream), REPOSITORY, ref, commit, dest))
    return source


def run_check(dest, ref="master", token=None, log=print):
    """Run both checks, print a report, and return the exit code (0 or 1)."""
    upstream = None
    try:
        commit, upstream = list_upstream(ref, token=token)
        upstream_label = "%s@%s (%s)" % (REPOSITORY, ref, commit)
    except NETWORK_ERRORS as e:
        log("::warning::Could not list upstream prototypes at %s@%s, upstream check skipped: %s" % (REPOSITORY, ref, e))
        upstream_label = None

    issues = check_consistency(dest, upstream)
    source = None
    try:
        source = read_source(dest)
    except ValueError:
        pass
    if source and isinstance(source.get("files"), dict):
        log("Recorded: %d file(s) from %s@%s (%s), synced %s" % (
            len(source["files"]), source.get("repository"), source.get("ref"),
            source.get("commit"), source.get("synced_at")))
    if upstream_label:
        log("Upstream: %d file(s) at %s" % (len(upstream), upstream_label))

    local_issues = [i for i in issues if i.startswith("local:")]
    upstream_issues = [i for i in issues if i.startswith("upstream:")]
    log("Local files vs %s: %s" % (SOURCE_JSON, "OK" if not local_issues else "%d issue(s)" % len(local_issues)))
    for issue in local_issues:
        log("  " + issue)
    if upstream_label:
        log("%s vs upstream: %s" % (SOURCE_JSON, "OK" if not upstream_issues else "%d issue(s)" % len(upstream_issues)))
        for issue in upstream_issues:
            log("  " + issue)
    if issues:
        log("Prototypes are out of sync. Run `python tools/sync_prototypes.py --ref %s` to update them." % ref)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sync or check the vendored threeBrain electrode prototypes.")
    parser.add_argument("--ref", default="master", help="upstream branch, tag or commit (default: master)")
    parser.add_argument("--check", action="store_true", help="only report differences; change nothing")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="destination folder (default: threebrainpy/prototypes)")
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    dest = os.path.abspath(args.dest)
    if args.check:
        return run_check(dest, ref=args.ref, token=token)
    try:
        sync(dest, ref=args.ref, token=token)
    except NETWORK_ERRORS as e:
        print("Sync failed: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
