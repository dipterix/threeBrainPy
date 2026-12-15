"""Tests for threebrainpy.core.prototypes and tools/sync_prototypes.py.

The R golden values (GOLDEN_JSON) come from tools/golden_prototype_fit.R, which
runs R `threeBrain` (ElectrodePrototype$set_transform_from_points and
$get_contact_positions) on the prototypes vendored in threebrainpy/prototypes.
To regenerate, from the repository root:

    Rscript tools/golden_prototype_fit.R > golden.json

and paste the printed JSON into GOLDEN_JSON.

The test that talks to GitHub is skipped unless THREEBRAINPY_NETWORK_TESTS=1.
"""

import importlib.util
import json
import os
import shutil
import sys
import urllib.error

import numpy as np
import pytest

from threebrainpy.core import prototypes as P

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEG = "SEEG-ADTECH-SD12R-SP05X-000"
DBS_DIR = "DBS-BSC-DB-2202"


def _load_sync_tool():
    path = os.path.join(REPO_ROOT, "tools", "sync_prototypes.py")
    spec = importlib.util.spec_from_file_location("sync_prototypes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync_tool = _load_sync_tool()


def shipped(name):
    """A shipped prototype, read by path (user folders may hold edited copies)."""
    return P.ElectrodePrototype.from_file(os.path.join(P.SHIPPED_PROTOTYPE_DIR, name + ".json"))


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def rigid(axis, angle, translation):
    m = np.eye(4)
    m[:3, :3] = rotation(axis, angle)
    m[:3, 3] = translation
    return m


def apply(m44, points):
    points = np.asarray(points, dtype=float)
    return points @ m44[:3, :3].T + m44[:3, 3]


# ---- search paths -------------------------------------------------------------

@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """Empty HOME and R user data folder; returns (home, r_data_root)."""
    if os.name == "nt":
        pytest.skip("HOME-based layout is tested on Unix only")
    home = tmp_path / "home"
    home.mkdir()
    r_data = tmp_path / "rdata"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("R_USER_DATA_DIR", str(r_data))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return home, r_data


def write_proto(folder, fname, description):
    folder.mkdir(parents=True, exist_ok=True)
    with open(os.path.join(P.SHIPPED_PROTOTYPE_DIR, SEEG + ".json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    data["description"] = description
    with open(str(folder / fname), "w", encoding="utf-8") as f:
        json.dump(data, f)


def test_r_user_data_dir_rules(fake_home, monkeypatch):
    home, r_data = fake_home
    assert P._r_user_data_dir("threeBrain") == os.path.join(str(r_data), "R", "threeBrain")
    monkeypatch.delenv("R_USER_DATA_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", "/xdg/data")
    assert P._r_user_data_dir("threeBrain") == os.path.join("/xdg/data", "R", "threeBrain")
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert P._r_user_data_dir("threeBrain") == os.path.join(
        str(home), "Library", "Application Support", "org.R-project.R", "R", "threeBrain")
    monkeypatch.setattr(sys, "platform", "linux")
    assert P._r_user_data_dir("threeBrain") == os.path.join(str(home), ".local", "share", "R", "threeBrain")


def test_search_paths_only_shipped(fake_home):
    assert P.prototype_search_paths() == [os.path.realpath(P.SHIPPED_PROTOTYPE_DIR)]
    # the folder does not exist, so it is not resolved
    assert P.default_template_directory() == os.path.join(str(fake_home[1]), "R", "threeBrain", "templates")


def test_search_paths_template_folder_overrides(fake_home):
    home, r_data = fake_home
    template_protos = r_data / "R" / "threeBrain" / "templates" / "prototypes"
    write_proto(template_protos, SEEG + ".json", "edited by user")
    write_proto(template_protos, "my-device.JSON", "custom device")
    write_proto(template_protos, ".hidden.json", "hidden")

    paths = P.prototype_search_paths()
    assert paths == [os.path.realpath(str(template_protos)), os.path.realpath(P.SHIPPED_PROTOTYPE_DIR)]

    available = P.list_electrode_prototypes()
    assert available[SEEG] == os.path.join(paths[0], SEEG + ".json")
    assert available["MY-DEVICE"] == os.path.join(paths[0], "my-device.JSON")
    assert available[DBS_DIR] == os.path.join(paths[1], DBS_DIR + ".json")
    assert ".HIDDEN" not in available
    assert "SOURCE" not in available

    assert P.load_prototype(SEEG.lower()).description == "edited by user"
    assert P.load_prototype("my-device").description == "custom device"


def test_search_paths_rave_folder_first(fake_home):
    home, r_data = fake_home
    template_protos = r_data / "R" / "threeBrain" / "templates" / "prototypes"
    rave_protos = home / "rave_data" / "others" / "three_brain" / "prototypes"
    write_proto(template_protos, SEEG + ".json", "template folder")
    write_proto(rave_protos, SEEG + ".json", "rave folder")

    # With the RAVE folder present, it is also the default template directory,
    # so the R user data folder is no longer searched (as in R)
    assert P.default_template_directory() == os.path.realpath(str(home / "rave_data" / "others" / "three_brain"))
    paths = P.prototype_search_paths()
    assert paths == [os.path.realpath(str(rave_protos)), os.path.realpath(P.SHIPPED_PROTOTYPE_DIR)]
    assert P.load_prototype(SEEG).description == "rave folder"


def test_load_prototype_unknown_name(fake_home):
    with pytest.raises(KeyError, match="No such electrode geometry prototype"):
        P.load_prototype("NOT-A-DEVICE")


# ---- shipped prototypes -------------------------------------------------------

def test_shipped_prototype_fields():
    proto = shipped(SEEG)
    assert proto.type == SEEG
    assert proto.n_channels == 12
    assert proto.contact_center.shape == (12, 3)
    assert proto.model_control_points.shape == (12, 3)
    assert proto.fix_control_index == 1
    np.testing.assert_array_equal(proto.model_control_point_orders, np.arange(1, 13))
    np.testing.assert_array_equal(proto.model_direction, [0, 0, 1])
    np.testing.assert_array_equal(proto.transform, np.eye(4))
    assert proto.channel_numbers is None
    assert proto.world_control_points is None and proto.world_up is None

    dbs = shipped(DBS_DIR)
    assert dbs.n_channels == 8
    assert np.all(np.isnan(dbs.model_control_point_orders))
    np.testing.assert_allclose(np.linalg.norm(dbs.model_up), 1.0)


def test_all_shipped_prototypes_parse():
    names = sorted(f[:-5] for f in os.listdir(P.SHIPPED_PROTOTYPE_DIR)
                   if f.lower().endswith(".json") and f != "SOURCE.json")
    assert len(names) > 50
    for name in names:
        proto = shipped(name)
        assert proto.type == name.upper()
        with open(proto.path, "r", encoding="utf-8") as f:
            n_center = len(json.load(f)["contact_center"]) // 3
        assert proto.n_channels == n_center, name
        assert proto.contact_center.shape == (n_center, 3)


def test_shipped_prototypes_match_source_json():
    # local part of `tools/sync_prototypes.py --check`
    assert sync_tool.check_consistency(sync_tool.DEFAULT_DEST, None) == []


# ---- sync tool ----------------------------------------------------------------

def test_git_blob_sha():
    # `printf 'hello\n' | git hash-object --stdin`
    assert sync_tool.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert sync_tool.git_blob_sha(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


class FakeUpstream(object):
    """Stands in for GitHub: `files` maps name -> bytes."""

    def __init__(self, files, commit="a" * 40):
        self.files = dict(files)
        self.commit = commit
        self.downloads = []
        self.fail = False

    def list_upstream(self, ref="master", token=None):
        if self.fail:
            raise urllib.error.URLError("offline")
        return self.commit, {k: sync_tool.git_blob_sha(v) for k, v in self.files.items()}

    def download_file(self, commit, name, token=None):
        self.downloads.append(name)
        return self.files[name]


@pytest.fixture
def fake_upstream(monkeypatch):
    upstream = FakeUpstream({"A.json": b'{"type": "A"}', "B.json": b'{"type": "B"}'})
    monkeypatch.setattr(sync_tool, "list_upstream", upstream.list_upstream)
    monkeypatch.setattr(sync_tool, "download_file", upstream.download_file)
    return upstream


def test_sync_then_check(tmp_path, fake_upstream):
    dest = str(tmp_path / "protos")
    os.makedirs(dest)
    with open(os.path.join(dest, "OLD.json"), "wb") as f:
        f.write(b"{}")
    source = sync_tool.sync(dest, ref="master", log=lambda *a: None)
    assert sorted(os.listdir(dest)) == ["A.json", "B.json", "SOURCE.json"]
    with open(os.path.join(dest, "A.json"), "rb") as f:
        assert f.read() == b'{"type": "A"}'
    assert source["commit"] == "a" * 40
    assert source["files"]["A.json"] == sync_tool.git_blob_sha(b'{"type": "A"}')
    with open(os.path.join(dest, "SOURCE.json"), "rb") as f:
        raw = f.read()
    assert json.loads(raw.decode("ascii")) == source

    _, upstream_files = fake_upstream.list_upstream()
    assert sync_tool.check_consistency(dest, upstream_files) == []
    assert sync_tool.main(["--check", "--dest", dest]) == 0

    # a second sync downloads nothing
    fake_upstream.downloads = []
    sync_tool.sync(dest, log=lambda *a: None)
    assert fake_upstream.downloads == []


def test_sync_rejects_bad_checksum(tmp_path, fake_upstream, monkeypatch):
    monkeypatch.setattr(sync_tool, "download_file", lambda commit, name, token=None: b"tampered")
    dest = str(tmp_path / "protos")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        sync_tool.sync(dest, log=lambda *a: None)
    assert not os.path.exists(os.path.join(dest, "SOURCE.json"))


def test_check_reports_local_edits(tmp_path, fake_upstream):
    dest = str(tmp_path / "protos")
    sync_tool.sync(dest, log=lambda *a: None)
    with open(os.path.join(dest, "A.json"), "ab") as f:
        f.write(b" ")
    os.remove(os.path.join(dest, "B.json"))
    with open(os.path.join(dest, "C.json"), "wb") as f:
        f.write(b"{}")
    issues = sync_tool.check_consistency(dest, None)
    assert issues == [
        "local: C.json is present but not recorded in SOURCE.json",
        "local: A.json was modified (blob differs from SOURCE.json)",
        "local: B.json is recorded in SOURCE.json but missing",
    ]
    assert sync_tool.main(["--check", "--dest", dest]) == 1


def test_check_reports_upstream_changes(tmp_path, fake_upstream, capsys):
    dest = str(tmp_path / "protos")
    sync_tool.sync(dest, log=lambda *a: None)
    fake_upstream.files["A.json"] = b'{"type": "A2"}'
    del fake_upstream.files["B.json"]
    fake_upstream.files["D.json"] = b'{"type": "D"}'
    _, upstream_files = fake_upstream.list_upstream()
    assert sync_tool.check_consistency(dest, upstream_files) == [
        "upstream: D.json was added upstream",
        "upstream: A.json was changed upstream",
        "upstream: B.json was removed upstream",
    ]
    capsys.readouterr()
    assert sync_tool.main(["--check", "--dest", dest]) == 1
    out = capsys.readouterr().out
    assert "Local files vs SOURCE.json: OK" in out
    assert "SOURCE.json vs upstream: 3 issue(s)" in out


def test_check_offline_warns_but_uses_local_result(tmp_path, fake_upstream, capsys):
    dest = str(tmp_path / "protos")
    sync_tool.sync(dest, log=lambda *a: None)
    fake_upstream.fail = True
    capsys.readouterr()
    assert sync_tool.main(["--check", "--dest", dest]) == 0
    assert "::warning::" in capsys.readouterr().out
    with open(os.path.join(dest, "A.json"), "ab") as f:
        f.write(b" ")
    assert sync_tool.main(["--check", "--dest", dest]) == 1


def test_check_without_source_json(tmp_path):
    assert sync_tool.check_consistency(str(tmp_path), None) == [
        "local: SOURCE.json is missing in %s" % tmp_path]


@pytest.mark.skipif(os.environ.get("THREEBRAINPY_NETWORK_TESTS") != "1",
                    reason="set THREEBRAINPY_NETWORK_TESTS=1 to query GitHub")
def test_network_vendored_prototypes_match_upstream(capsys):
    commit, files = sync_tool.list_upstream("master", token=os.environ.get("GITHUB_TOKEN"))
    assert len(commit) == 40 and files
    assert sync_tool.main(["--check"]) == 0, capsys.readouterr().out


# ---- rigid fit ----------------------------------------------------------------

def test_qr_rank_matches_r():
    # values from R: qr(x)$rank (LINPACK dqrdc2, tol = 1e-7)
    def c(*columns):
        return np.column_stack(columns)

    assert P._qr_rank(c([1e-9, 2e-9], [0, 0], [3, 5])) == 2
    assert P._qr_rank(c([0, 0, 0], [0, 0, 0], [3, 5, 8])) == 1
    assert P._qr_rank(np.array([[-6.59, 7.93, 0], [0, 10.35, 0], [6.59, 7.93, 0]])) == 2
    assert P._qr_rank(c([1, 2, 3], [2, 4, 6 + 1e-9], [0, 0, 1])) == 2
    assert P._qr_rank(c([1, 2, 3], [2, 4, 6 + 1e-6], [0, 0, 1])) == 2
    assert P._qr_rank(c([1, 2], np.array([1, 2]) + 1e-8, [5, 1])) == 2
    assert P._qr_rank(np.zeros((2, 3))) == 0


def custom_proto(mcp, fixed=None, orders=None):
    data = dict(shipped(SEEG).data)
    data["model_control_points"] = list(np.ravel(mcp))
    data["fix_control_index"] = fixed
    data["model_control_point_orders"] = orders
    return P.ElectrodePrototype(data)


def test_register_points_rigid_recovers_known_transform():
    known = rigid([1, 2, 3], 0.7, [10, -20, 30])
    model = np.array([[0, 0, 3.2], [2, 0, 8.2], [0, 3, 13.2], [-1, -1, 20], [4, 1, -2]])
    np.testing.assert_allclose(P.register_points_rigid(model, apply(known, model)), known, atol=1e-10)


def test_fit_transform_recovers_known_transform():
    known = rigid([-0.4, 1, 0.2], 2.1, [5, 6, -7])
    model = np.array([[0, 0, 3.2], [2, 0, 8.2], [0, 3, 13.2], [-1, -1, 20]])
    proto = custom_proto(model, fixed=2, orders=[1, None, 3, None])
    points = apply(known, model)
    m44 = P.fit_transform(proto, points)
    np.testing.assert_allclose(m44, known, atol=1e-10)
    # one point missing: still exact
    points[3] = np.nan
    np.testing.assert_allclose(P.fit_transform(proto, points), known, atol=1e-10)


def test_fit_transform_collinear_shaft():
    # sEEG: control points on one line, so only the axis and contacts are defined
    proto = shipped(SEEG)
    known = rigid([1, 2, 3], 0.7, [10, -20, 30])
    points = apply(known, proto.model_control_points)
    m44 = P.fit_transform(proto, points)
    np.testing.assert_allclose(m44[:3, :3] @ m44[:3, :3].T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(m44[:3, :3]), 1.0)
    np.testing.assert_allclose(m44 @ [0, 0, 1, 0], known @ [0, 0, 1, 0], atol=1e-10)
    np.testing.assert_allclose(P.contact_positions(proto, m44), apply(known, proto.contact_center), atol=1e-10)


def test_fit_transform_fixed_point_missing_uses_centroid():
    # R stops with an error here (see the note in fit_transform)
    proto = shipped(SEEG)
    known = rigid([1, 2, 3], 0.7, [10, -20, 30])
    points = apply(known, proto.model_control_points) + 0.2 * np.sin(np.arange(36)).reshape(3, 12).T
    points[0] = np.nan
    m44 = P.fit_transform(proto, points)
    np.testing.assert_allclose(
        apply(m44, proto.model_control_points[1:].mean(axis=0)[None]), points[1:].mean(axis=0)[None], atol=1e-10)


def test_fit_transform_needs_two_points():
    proto = shipped(SEEG)
    points = np.full((12, 3), np.nan)
    points[4] = [1, 2, 3]
    with pytest.raises(ValueError, match="at least 2"):
        P.fit_transform(proto, points)


def test_fit_transform_world_up():
    proto = shipped(DBS_DIR)
    known = rigid([1, 2, 3], 0.7, [10, -20, 30])
    points = apply(known, proto.model_control_points)
    up = np.array([0.2, 1.0, 0.1])
    m44 = P.fit_transform(proto, points, up=up)
    axis = known[:3, :3] @ proto.model_direction
    facing = m44[:3, :3] @ proto.model_up
    # model_up ends up perpendicular to the lead, in the plane of `up` and the lead
    np.testing.assert_allclose(np.dot(facing, axis), 0, atol=1e-10)
    np.testing.assert_allclose(np.dot(np.cross(axis, up), facing), 0, atol=1e-10)
    assert np.dot(facing, up) > 0
    np.testing.assert_allclose(points[0], apply(m44, proto.model_control_points[:1])[0], atol=1e-10)


# ---- contact positions --------------------------------------------------------

def test_contact_positions_basic():
    proto = shipped(SEEG)
    np.testing.assert_allclose(P.contact_positions(proto, np.eye(4)), proto.contact_center)
    m44 = rigid([0, 0, 1], 0.5, [1, 2, 3])
    expected = apply(m44, proto.contact_center)
    np.testing.assert_allclose(P.contact_positions(proto, m44), expected)
    got = P.contact_positions(proto, m44, channels=[3, 99, np.nan, 1])
    np.testing.assert_allclose(got[[0, 3]], expected[[2, 0]])
    assert np.all(np.isnan(got[[1, 2]]))

    # channel numbers assigned to contacts (R: set_contact_channels)
    proto.channel_numbers = np.arange(101, 113, dtype=float)
    np.testing.assert_allclose(P.contact_positions(proto, m44, channels=[103]), expected[[2]])


def test_contact_positions_world_override():
    proto = shipped(SEEG)
    m44 = rigid([0, 0, 1], 0.5, [1, 2, 3])
    world = apply(m44, proto.model_control_points) + 0.5
    world[[3, 7]] = np.nan
    got = P.contact_positions(proto, m44, world_points=world)
    expected = world.copy()
    expected[[3, 7]] = apply(m44, proto.contact_center[[3, 7]])
    np.testing.assert_allclose(got, expected)

    # control points that are not contacts are never used as contact positions
    dbs = shipped(DBS_DIR)
    np.testing.assert_allclose(
        P.contact_positions(dbs, m44, world_points=np.ones((2, 3))), apply(m44, dbs.contact_center))


# ---- R golden values ----------------------------------------------------------

def golden_cases():
    return json.loads(GOLDEN_JSON)


def golden_proto(case):
    proto = shipped(case["type"])
    if case["model_control_points"] is not None:
        proto = custom_proto(case["model_control_points"], case["fix_control_index"],
                             case["model_control_point_orders"])
    if case["previous"] is not None:
        proto.transform = np.array(case["previous"], dtype=float)
    return proto


def as_array(x):
    return np.array(x, dtype=float)


# Prototypes with collinear control points and no `model_up`: the roll about
# the shaft comes from the SVD null space and may differ between LAPACK
# builds, so only roll-free quantities are compared
ROLL_FREE = {"seeg_full", "seeg_2pt", "dbs_full"}


GOLDEN_LABELS = [
    "seeg_full",
    "seeg_2pt",
    "dbs_full",
    "dbs_dir_2pt",
    "dbs_dir_previous",
    "dbs_dir_up",
    "dbs_dir_tilted",
    "dbs_dir_gimbal_branch",
    "custom_3d",
]


def test_golden_labels():
    assert [c["label"] for c in golden_cases()] == GOLDEN_LABELS


@pytest.mark.parametrize("label", GOLDEN_LABELS)
def test_fit_matches_r(label):
    case = [c for c in golden_cases() if c["label"] == label][0]
    proto = golden_proto(case)
    points = as_array(case["points"])
    m44 = P.fit_transform(proto, points, up=case["up"])
    expected = as_array(case["transform"])
    if label in ROLL_FREE:
        np.testing.assert_allclose(m44 @ [0, 0, 1, 0], expected @ [0, 0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(m44[:, 3], expected[:, 3], atol=1e-9)
    else:
        np.testing.assert_allclose(m44, expected, atol=1e-9)
    np.testing.assert_allclose(P.contact_positions(proto, m44), as_array(case["contacts_model"]), atol=1e-9)

    got = P.contact_positions(proto, m44, world_points=points)
    r_contacts = as_array(case["contacts"])
    if label == "seeg_2pt":
        # R keeps only complete rows of the world points (1 and 12) and indexes
        # them by control point number: contact 2 gets point 12, and contact 12
        # falls back to the model. Rows here stay aligned.
        np.testing.assert_allclose(r_contacts[1], points[11], atol=1e-9)
        np.testing.assert_allclose(got[1], as_array(case["contacts_model"])[1], atol=1e-9)
        np.testing.assert_allclose(got[11], points[11], atol=1e-9)
        same = [i for i in range(12) if i not in (1, 11)]
        np.testing.assert_allclose(got[same], r_contacts[same], atol=1e-9)
    else:
        np.testing.assert_allclose(got, r_contacts, atol=1e-9)


GOLDEN_JSON = r"""
[
  {
    "label": "seeg_full",
    "type": "SEEG-ADTECH-SD12R-SP05X-000",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [13.4206995293812, -20.3876539865847, 37.6684153139064],
      [15.240763036497, -20.8126803867816, 42.2872541439279],
      [17.0348775266924, -21.3572811152354, 46.7302354503452],
      [18.9681521616904, -21.8489424473677, 51.1234028502776],
      [21.0777529078522, -22.1638228954355, 55.6385986367382],
      [23.2387323181048, -22.340612501238, 60.3354727669288],
      [25.2789056385547, -22.5449613901144, 65.1066409666783],
      [27.1371566771474, -22.9171818096421, 69.776413336888],
      [28.9196277487901, -23.4432456962968, 74.2623228365271],
      [30.8021329205269, -23.9676820123631, 78.6509450998405],
      [32.8685153691059, -24.3365161010188, 83.1183011974877]
    ],
    "transform": [
      [0, 0.919745377490994, 0.392515529099103, 10.175422979346],
      [-0.99667678710049, 0.0319734728470229, -0.0749204851101784, -19.9046593984908],
      [-0.0814578544711542, -0.391211116429543, 0.916688867788252, 29.9713701180929],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [13.4206995293812, -20.3876539865847, 37.6684153139064],
      [15.240763036497, -20.8126803867816, 42.2872541439279],
      [17.0348775266924, -21.3572811152354, 46.7302354503452],
      [18.9681521616904, -21.8489424473677, 51.1234028502776],
      [21.0777529078522, -22.1638228954355, 55.6385986367382],
      [23.2387323181048, -22.340612501238, 60.3354727669288],
      [25.2789056385547, -22.5449613901144, 65.1066409666783],
      [27.1371566771474, -22.9171818096421, 69.776413336888],
      [28.9196277487901, -23.4432456962968, 74.2623228365271],
      [30.8021329205269, -23.9676820123631, 78.6509450998405],
      [32.8685153691059, -24.3365161010188, 83.1183011974877]
    ],
    "contacts_model": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [13.3960128956041, -20.5193819788199, 37.4928022782956],
      [15.3585905410996, -20.8939844043707, 42.0762466172368],
      [17.3211681865952, -21.2685868299216, 46.6596909561781],
      [19.2837458320907, -21.6431892554725, 51.2431352951193],
      [21.2463234775862, -22.0177916810234, 55.8265796340606],
      [23.2089011230817, -22.3923941065743, 60.4100239730019],
      [25.1714787685772, -22.7669965321252, 64.9934683119431],
      [27.1340564140727, -23.1415989576761, 69.5769126508844],
      [29.0966340595683, -23.516201383227, 74.1603569898256],
      [31.0592117050638, -23.8908038087779, 78.7438013287669],
      [33.0217893505593, -24.2654062343288, 83.3272456677082]
    ]
  },
  {
    "label": "seeg_2pt",
    "type": "SEEG-ADTECH-SD12R-SP05X-000",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [null, null, null],
      [32.8685153691059, -24.3365161010188, 83.1183011974877]
    ],
    "transform": [
      [0, 0.920185927912231, 0.391481619073368, 10.1787366609785],
      [-0.996533168104996, 0.0325698705339044, -0.0765561780656816, -19.8994170025685],
      [-0.0831964234004064, -0.390124418110056, 0.916995797988011, 29.9703864068027],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [32.8685153691059, -24.3365161010188, 83.1183011974877],
      [15.3482514408423, -20.9103413339258, 42.0793159192344],
      [17.3056595362091, -21.2931222242542, 46.6642949091745],
      [19.263067631576, -21.6759031145826, 51.2492738991145],
      [21.2204757269428, -22.058684004911, 55.8342528890546],
      [23.1778838223096, -22.4414648952394, 60.4192318789946],
      [25.1352919176765, -22.8242457855678, 65.0042108689347],
      [27.0927000130433, -23.2070266758962, 69.5891898588747],
      [29.0501081084102, -23.5898075662246, 74.1741688488148],
      [31.007516203777, -23.972588456553, 78.7591478387548],
      [32.9649242991438, -24.3553693468815, 83.3441268286949]
    ],
    "contacts_model": [
      [11.4334352501086, -20.144779553269, 32.9093579393543],
      [13.3908433454754, -20.5275604435974, 37.4943369292943],
      [15.3482514408423, -20.9103413339258, 42.0793159192344],
      [17.3056595362091, -21.2931222242542, 46.6642949091745],
      [19.263067631576, -21.6759031145826, 51.2492738991145],
      [21.2204757269428, -22.058684004911, 55.8342528890546],
      [23.1778838223096, -22.4414648952394, 60.4192318789946],
      [25.1352919176765, -22.8242457855678, 65.0042108689347],
      [27.0927000130433, -23.2070266758962, 69.5891898588747],
      [29.0501081084102, -23.5898075662246, 74.1741688488148],
      [31.007516203777, -23.972588456553, 78.7591478387548],
      [32.9649242991438, -24.3553693468815, 83.3441268286949]
    ]
  },
  {
    "label": "dbs_full",
    "type": "DBS-MEDTRONIC-3387",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [10.9723116443718, -20.2565255511565, 32.1022457490206],
      [12.163313683095, -20.4027521717637, 34.7546769900695],
      [13.2707153357398, -20.5232894603256, 37.4571252811653],
      [14.3651424799245, -20.7042297937888, 40.2515122106823]
    ],
    "transform": [
      [0, 0.923596287558139, 0.383366531675397, 10.1097369481022],
      [-0.998550054954536, 0.0206370436097967, -0.0497182077446508, -20.1446595837311],
      [-0.0538311039297256, -0.382810671272198, 0.922257123696985, 30.0271672207024],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [10.9723116443718, -20.2565255511565, 32.1022457490206],
      [12.163313683095, -20.4027521717637, 34.7546769900695],
      [13.2707153357398, -20.5232894603256, 37.4571252811653],
      [14.3651424799245, -20.7042297937888, 40.2515122106823]
    ],
    "contacts_model": [
      [10.9723116443718, -20.2565255511565, 32.1022457490206],
      [12.122411239398, -20.4056801743905, 34.8690171201116],
      [13.2725108344242, -20.5548347976244, 37.6357884912026],
      [14.4226104294504, -20.7039894208584, 40.4025598622935]
    ]
  },
  {
    "label": "dbs_dir_2pt",
    "type": "DBS-BSC-DB-2202",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [10.2960548486303, -20.0535443745634, 30.6870113001655],
      [14.4408227294552, -20.8031656184511, 40.3051695024823]
    ],
    "transform": [
      [0.918445280684748, -0.0252736646654515, 0.3947397981738, 10],
      [0.0580849567052299, 0.995755617022279, -0.0713924994178757, -20],
      [-0.391260021203886, 0.088498548253393, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [10.2960548486303, -20.0535443745634, 30.6870113001655],
      [11.3698026153603, -19.6169409256481, 32.4416977598607],
      [10.4885450125329, -20.2340845952576, 32.7733604477227],
      [11.3982557070407, -20.7379625992918, 32.342066094237],
      [12.1592822117079, -19.7597259244839, 34.2737278936353],
      [11.2780246088805, -20.3768695940933, 34.6053905814973],
      [12.1877353033883, -20.8807475981276, 34.1740962280117],
      [12.6644936376731, -20.4818993710707, 36.1831017014894]
    ],
    "contacts_model": [
      [10.2960548486303, -20.0535443745634, 30.6870113001655],
      [11.3698026153603, -19.6169409256481, 32.4416977598607],
      [10.4885450125329, -20.2340845952576, 32.7733604477227],
      [11.3982557070407, -20.7379625992918, 32.342066094237],
      [12.1592822117079, -19.7597259244839, 34.2737278936353],
      [11.2780246088805, -20.3768695940933, 34.6053905814973],
      [12.1877353033883, -20.8807475981276, 34.1740962280117],
      [12.6644936376731, -20.4818993710707, 36.1831017014894]
    ]
  },
  {
    "label": "dbs_dir_previous",
    "type": "DBS-BSC-DB-2202",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": [
      [0.490294889389531, -0.507272176047909, -0.708721285729536, -5],
      [0.262613722954884, 0.861360209913952, -0.434847813945025, 7],
      [0.831050512276049, 0.0270837254566502, 0.555537143547671, 2],
      [0, 0, 0, 1]
    ],
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [14.5317524721378, -20.8788458679819, 40.2772279526624]
    ],
    "transform": [
      [0.337207001014761, -0.855613630272752, 0.392704410668014, 10.0856736391101],
      [0.939311631819488, 0.333749879394423, -0.0794019919952881, -19.979880879761],
      [-0.0631276230761313, 0.395646728402612, 0.916230631178126, 29.9039458993156],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [10.7935781312964, -19.7050922702955, 32.6257732009735],
      [10.9464262177876, -20.8087889184307, 32.4646130900549],
      [11.7568279562575, -20.0808278845178, 32.1803541141379],
      [11.5789869526325, -19.8638962542861, 34.4582344633298],
      [11.7318350391236, -20.9675929024212, 34.2970743524112],
      [12.5422367775935, -20.2396318685084, 34.0128153764941],
      [12.7364284111192, -20.5158443257291, 36.0885026597679]
    ],
    "contacts_model": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [10.7935781312964, -19.7050922702955, 32.6257732009735],
      [10.9464262177876, -20.8087889184307, 32.4646130900549],
      [11.7568279562575, -20.0808278845178, 32.1803541141379],
      [11.5789869526325, -19.8638962542861, 34.4582344633298],
      [11.7318350391236, -20.9675929024212, 34.2970743524112],
      [12.5422367775935, -20.2396318685084, 34.0128153764941],
      [12.7364284111192, -20.5158443257291, 36.0885026597679]
    ]
  },
  {
    "label": "dbs_dir_up",
    "type": "DBS-BSC-DB-2202",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": [0.2, 1, 0.1],
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [14.5317524721378, -20.8788458679819, 40.2772279526624]
    ],
    "transform": [
      [0.864659640384819, -0.313284139610486, 0.392704410668014, 10.0856736391101],
      [0.371255781996338, 0.925129433107318, -0.0794019919952881, -19.979880879761],
      [-0.338427024074441, 0.214449480920449, 0.916230631178126, 29.9039458993156],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [11.2702775093855, -19.5568228707031, 32.4343049650413],
      [10.603582002197, -20.4395526160456, 32.6435577007038],
      [11.622972793759, -20.5983335864953, 32.1928777394211],
      [12.0556863307215, -19.7156268546937, 34.2667662273976],
      [11.3889908235331, -20.5983566000362, 34.4760189630601],
      [12.408381615095, -20.7571375704859, 34.0253390017774],
      [12.7364284111192, -20.5158443257291, 36.0885026597679]
    ],
    "contacts_model": [
      [10.3802019471111, -20.0394323737574, 30.5911188726992],
      [11.2702775093855, -19.5568228707031, 32.4343049650413],
      [10.603582002197, -20.4395526160456, 32.6435577007038],
      [11.622972793759, -20.5983335864953, 32.1928777394211],
      [12.0556863307215, -19.7156268546937, 34.2667662273976],
      [11.3889908235331, -20.5983566000362, 34.4760189630601],
      [12.408381615095, -20.7571375704859, 34.0253390017774],
      [12.7364284111192, -20.5158443257291, 36.0885026597679]
    ]
  },
  {
    "label": "dbs_dir_tilted",
    "type": "DBS-BSC-DB-2202",
    "known": [
      [1, 0, 0, 20],
      [0, 0.267498828624587, -0.963558185417193, 15],
      [0, 0.963558185417193, 0.267498828624587, -10],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [20, 14.2773313609371, -9.79937587853156],
      [20, 4.15997041405658, -6.99063817797339]
    ],
    "transform": [
      [0.932190895277292, 0.361967035463342, 0, 20],
      [-0.0968257579871586, 0.249359972541181, -0.963558185417193, 15],
      [-0.348776299871899, 0.898220167515816, 0.267498828624588, -10],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [20, 14.2773313609371, -9.79937587853156],
      [20.5067132852274, 12.4591113473003, -8.8721223864461],
      [19.3940759180698, 12.4131517327944, -9.03767362636565],
      [20.0992107967028, 12.1783818902135, -9.88333865103541],
      [20.5067132852274, 10.5319949764659, -8.33712472919692],
      [19.3940759180698, 10.48603536196, -8.50267596911647],
      [20.0992107967028, 10.2512655193791, -9.34834099378623],
      [20, 8.49598224843395, -8.19438290678403]
    ],
    "contacts_model": [
      [20, 14.2773313609371, -9.79937587853156],
      [20.5067132852274, 12.4591113473003, -8.8721223864461],
      [19.3940759180698, 12.4131517327944, -9.03767362636565],
      [20.0992107967028, 12.1783818902135, -9.88333865103541],
      [20.5067132852274, 10.5319949764659, -8.33712472919692],
      [19.3940759180698, 10.48603536196, -8.50267596911647],
      [20.0992107967028, 10.2512655193791, -9.34834099378623],
      [20, 8.49598224843395, -8.19438290678403]
    ]
  },
  {
    "label": "dbs_dir_gimbal_branch",
    "type": "DBS-BSC-DB-2202",
    "known": [
      [0.633749414312294, -0.366250585687706, -0.681338526976302, 20],
      [-0.366250585687706, 0.633749414312294, -0.681338526976302, 15],
      [0.681338526976302, 0.681338526976302, 0.267498828624588, -10],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": null,
    "fix_control_index": null,
    "model_control_point_orders": null,
    "points": [
      [19.4889961047678, 14.4889961047678, -9.79937587853156],
      [12.3349415715166, 7.3349415715166, -6.99063817797339]
    ],
    "transform": [
      [0.553061507599935, -0.479479697660965, -0.681338526976302, 20],
      [-0.239806806248239, 0.691571042868904, -0.681338526976302, 15],
      [0.797881986567128, 0.540211729043499, 0.267498828624588, -10],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [19.4889961047678, 14.4889961047678, -9.79937587853156],
      [18.0361649189718, 13.4376671788154, -8.70098139336948],
      [17.7668290708752, 13.2821934748765, -9.78300151255102],
      [18.5759631625985, 12.6590964987536, -9.30915175792665],
      [16.6734878650192, 12.0749901248628, -8.16598373612031],
      [16.4041520169226, 11.9195164209239, -9.24800385530184],
      [17.2132861086459, 11.296419444801, -8.77415410067748],
      [15.40096494291, 10.40096494291, -8.19438290678403]
    ],
    "contacts_model": [
      [19.4889961047678, 14.4889961047678, -9.79937587853156],
      [18.0361649189718, 13.4376671788154, -8.70098139336948],
      [17.7668290708752, 13.2821934748765, -9.78300151255102],
      [18.5759631625985, 12.6590964987536, -9.30915175792665],
      [16.6734878650192, 12.0749901248628, -8.16598373612031],
      [16.4041520169226, 11.9195164209239, -9.24800385530184],
      [17.2132861086459, 11.296419444801, -8.77415410067748],
      [15.40096494291, 10.40096494291, -8.19438290678403]
    ]
  },
  {
    "label": "custom_3d",
    "type": "SEEG-ADTECH-SD12R-SP05X-000",
    "known": [
      [0.781639173907025, -0.482929284214212, 0.3947397981738, 10],
      [0.550117230704358, 0.832030133774635, -0.0713924994178759, -20],
      [-0.293957878438581, 0.272956338888314, 0.916015066887317, 30],
      [0, 0, 0, 1]
    ],
    "previous": null,
    "up": null,
    "model_control_points": [
      [0, 0, 3.205],
      [2, 0, 8.205],
      [0, 3, 13.205],
      [-1, -1, 20]
    ],
    "fix_control_index": 2,
    "model_control_point_orders": [1, null, 3, null],
    "points": [
      [11.5175823485894, -20.5164902430332, 33.0594638349464],
      [15.0749076198778, -19.5693656457746, 36.7647815336665],
      [13.8060871846603, -18.2495515738735, 42.6148509129467],
      [17.3690453251908, -22.5131898788495, 48.1803310018965]
    ],
    "transform": [
      [0.803043778452998, -0.462294973709089, 0.376037294920658, 10.3834340581478],
      [0.512604438699276, 0.857680070089338, -0.040268930918886, -20.2641679449837],
      [-0.303903569103315, 0.225096100932163, 0.925729099700017, 29.7769814088345],
      [0, 0, 0, 1]
    ],
    "contacts": [
      [11.5175823485894, -20.5164902430332, 33.0594638349464],
      [13.4688200629718, -20.5945745231732, 37.3725886718731],
      [13.8060871846603, -18.2495515738735, 42.6148509129467],
      [17.2291930121784, -20.997263832362, 46.6298796688733],
      [19.1093794867817, -21.1986084869565, 51.2585251673733],
      [20.9895659613849, -21.3999531415509, 55.8871706658734],
      [22.8697524359882, -21.6012977961453, 60.5158161643735],
      [24.7499389105915, -21.8026424507398, 65.1444616628736],
      [26.6301253851948, -22.0039871053342, 69.7731071613737],
      [28.5103118597981, -22.2053317599286, 74.4017526598738],
      [30.3904983344014, -22.4066764145231, 79.0303981583739],
      [32.2706848090047, -22.6080210691175, 83.6590436568739]
    ],
    "contacts_model": [
      [11.5886335883685, -20.3932298685788, 32.743943173373],
      [13.4688200629718, -20.5945745231732, 37.3725886718731],
      [15.3490065375751, -20.7959191777676, 42.0012341703732],
      [17.2291930121784, -20.997263832362, 46.6298796688733],
      [19.1093794867817, -21.1986084869565, 51.2585251673733],
      [20.9895659613849, -21.3999531415509, 55.8871706658734],
      [22.8697524359882, -21.6012977961453, 60.5158161643735],
      [24.7499389105915, -21.8026424507398, 65.1444616628736],
      [26.6301253851948, -22.0039871053342, 69.7731071613737],
      [28.5103118597981, -22.2053317599286, 74.4017526598738],
      [30.3904983344014, -22.4066764145231, 79.0303981583739],
      [32.2706848090047, -22.6080210691175, 83.6590436568739]
    ]
  }
]
"""
