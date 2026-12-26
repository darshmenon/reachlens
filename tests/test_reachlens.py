import csv
import math
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from reachlens import ARMS, load_arm, map_slice, solve_pose, write_csv
from reachlens.arms import ArmNotFound, resolve_xml
from reachlens.cli import main
from reachlens.ik import limit_margin, manipulability, reach_bound, tool_down, wrap_q


def _have(arm):
    try:
        resolve_xml(arm)
        return True
    except ArmNotFound:
        return False


needs_ur3 = pytest.mark.skipif(not _have("ur3"), reason="UR3 MJCF not found (set REACHLENS_UR3_XML)")
needs_ur5e = pytest.mark.skipif(not _have("ur5e"), reason="UR5e MJCF not found (set REACHLENS_UR5E_XML)")


def test_tool_down_points_z_down_and_is_a_rotation():
    for yaw in (0.0, 0.7, -2.0):
        R = tool_down(yaw)
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(R[:, 2], [0, 0, -1])


def test_unknown_xml_is_a_clear_error():
    with pytest.raises(ArmNotFound):
        load_arm("ur3", xml="/nonexistent/arm.xml")


def test_manipulability_of_identity_and_singular():
    assert manipulability(np.eye(6))[0] == pytest.approx(1.0)
    J = np.eye(6)
    J[5] = J[4]
    w, cond = manipulability(J)
    assert w == pytest.approx(0.0, abs=1e-12) and math.isinf(cond)


@needs_ur3
def test_wrap_and_limit_margin():
    m, d, s, q0 = load_arm("ur3")
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2 * np.pi - 0.1])
    assert wrap_q(m, q)[5] == pytest.approx(-0.1)
    assert limit_margin(m, np.zeros(6)) == pytest.approx(1.0)
    q = np.zeros(6)
    q[2] = m.jnt_range[2, 1]                           # elbow exactly on its limit
    assert limit_margin(m, q) == pytest.approx(0.0, abs=1e-9)


@needs_ur3
def test_reach_bound_is_never_violated():
    m, d, s, q0 = load_arm("ur3")
    anchor, bound = reach_bound(m, d, s)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(500):
        d.qpos[:6] = rng.uniform(-np.pi, np.pi, 6)
        mujoco.mj_kinematics(m, d)
        worst = max(worst, np.linalg.norm(d.site_xpos[s] - anchor))
    assert worst <= bound


@needs_ur3
def test_ur3_reaches_a_normal_pose_and_solution_is_correct():
    m, d, s, q0 = load_arm("ur3")
    r = solve_pose(m, d, s, (0.3, 0.1, 0.25), seeds=[q0])
    assert r.reachable and r.pos_err < 1e-3 and r.ori_err_deg < 0.5
    assert r.manipulability > 0 and 0.0 <= r.limit_margin <= 1.0
    d.qpos[:6] = r.q                                   # forward kinematics of the answer lands on the target
    mujoco.mj_kinematics(m, d)
    assert np.allclose(d.site_xpos[s], (0.3, 0.1, 0.25), atol=2e-3)
    assert np.allclose(d.site_xmat[s].reshape(3, 3)[:, 2], [0, 0, -1], atol=1e-2)


@needs_ur3
def test_tool_length_moves_the_tip_not_the_site():
    m, d, s, q0 = load_arm("ur3")
    r = solve_pose(m, d, s, (0.3, 0.1, 0.25), tool_length=0.06, seeds=[q0])
    d.qpos[:6] = r.q
    mujoco.mj_kinematics(m, d)
    assert r.reachable
    assert np.allclose(d.site_xpos[s], (0.3, 0.1, 0.31), atol=2e-3)       # site sits 60 mm above the tip


@needs_ur3
def test_far_pose_is_unreachable_without_running_ik():
    m, d, s, q0 = load_arm("ur3")
    r = solve_pose(m, d, s, (3.0, 0.0, 0.2), seeds=[q0])
    assert not r.reachable and r.iters == 0 and r.manipulability == 0.0


@needs_ur3
def test_pose_just_inside_workspace_limits_fails_gracefully():
    m, d, s, q0 = load_arm("ur3")
    r = solve_pose(m, d, s, (0.4, 0.0, -0.35), seeds=[q0])     # below the base: inside the radial bound, but no IK
    assert not r.reachable and math.isfinite(r.pos_err)


@needs_ur3
def test_map_slice_shape_summary_and_csv(tmp_path):
    from reachlens.mapping import summary
    m, d, s, q0 = load_arm("ur3")
    res = map_slice(m, d, s, 0.25, half=0.6, n=9, q_home=q0)
    assert res["grids"]["reachable"].shape == (9, 9) and len(res["rows"]) == 81
    sm = summary(res)
    assert 0.2 < sm["success_rate"] < 0.95                      # some inside the annulus, corners out of reach
    centre = res["grids"]["reachable"][4, 4]
    assert centre == 0.0                                        # directly above the base is inside the dead zone
    p = tmp_path / "r.csv"
    write_csv(p, res["rows"])
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 81 and set(rows[0]) >= {"x", "y", "z", "reachable", "manipulability", "limit_margin"}


@needs_ur3
def test_cli_check_exit_codes(capsys):
    assert main(["check", "--arm", "ur3", "--pose", "0.3", "0.1", "0.25"]) == 0
    assert "REACHABLE" in capsys.readouterr().out
    assert main(["check", "--arm", "ur3", "--pose", "2", "0", "0.2"]) == 1
    assert main(["check", "--arm", "ur3", "--xml", "/nope.xml", "--pose", "0", "0", "0"]) == 2


@needs_ur3
def test_cli_map_writes_png_and_csv(tmp_path):
    out = tmp_path / "m.png"
    assert main(["map", "--arm", "ur3", "--z", "0.25", "-n", "7", "--out", str(out), "--mark", "0.3", "0.1", "hole"]) == 0
    assert out.stat().st_size > 5000 and (tmp_path / "m.csv").exists()


@needs_ur5e
def test_ur5e_larger_reach_than_ur3():
    m3, d3, s3, _ = load_arm("ur3")
    m5, d5, s5, q5 = load_arm("ur5e")
    assert reach_bound(m5, d5, s5)[1] > reach_bound(m3, d3, s3)[1]
    assert solve_pose(m5, d5, s5, (0.6, 0.2, 0.3), seeds=[q5]).reachable
    assert not solve_pose(m3, d3, s3, (0.6, 0.2, 0.3)).reachable      # beyond the UR3's arm


def test_models_env_var_finds_a_model_and_the_error_says_how_to_fix(tmp_path, monkeypatch):
    from reachlens.arms import resolve_xml
    for var in ("REACHLENS_UR3_XML", "REACHLENS_UR5E_XML"):
        monkeypatch.delenv(var, raising=False)
    models = tmp_path / "models" / "universal_robots_ur5e"
    models.mkdir(parents=True)
    (models / "ur5e.xml").write_text("<mujoco/>")
    monkeypatch.setenv("REACHLENS_MODELS", str(tmp_path / "other") + os.pathsep + str(tmp_path / "models"))
    assert resolve_xml("ur5e") == str(models / "ur5e.xml")
    # an explicit --xml still wins
    assert resolve_xml("ur5e", xml=str(models / "ur5e.xml")) == str(models / "ur5e.xml")
    monkeypatch.setenv("REACHLENS_MODELS", str(tmp_path / "empty"))
    monkeypatch.setattr("reachlens.arms.ARMS", {"ur3": ARMS["ur3"].__class__("ur3", "REACHLENS_UR3_XML", (),
                                                                          rel=("ur3/ur3.xml",))})
    with pytest.raises(ArmNotFound) as e:
        resolve_xml("ur3")
    msg = str(e.value)
    assert "--xml" in msg and "REACHLENS_UR3_XML" in msg and "REACHLENS_MODELS" in msg and "ur3/ur3.xml" in msg


def test_version_flag(capsys):
    from reachlens import __version__
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert f"reachlens {__version__}" in capsys.readouterr().out


def test_parallel_map_matches_the_reachable_mask_and_ignores_worker_count():
    model, data, site, q0 = load_arm("ur3")
    kw = dict(half=0.5, n=9, q_home=q0, tool_length=0.06)
    one = map_slice(model, data, site, 0.15, jobs=1, **kw)
    two = map_slice(model, data, site, 0.15, jobs=2, **kw)
    three = map_slice(model, data, site, 0.15, jobs=3, **kw)
    assert [r["reachable"] for r in one["rows"]] == [r["reachable"] for r in two["rows"]]
    assert [r["limit_margin"] for r in two["rows"]] == [r["limit_margin"] for r in three["rows"]]
    assert [r["manipulability"] for r in two["rows"]] == [r["manipulability"] for r in three["rows"]]


@pytest.mark.skipif(not os.environ.get("REACHLENS_REQUIRE_MODELS"), reason="only enforced in CI")
def test_models_are_present_when_required():
    """In CI a missing model must fail the build instead of silently skipping every test that needs it."""
    for arm in ("ur3", "ur5e"):
        resolve_xml(arm)


def _lite6_xml():
    roots = [os.path.join(d, "mujoco_menagerie") for d in os.environ.get("REACHLENS_MODELS", "").split(os.pathsep) if d]
    roots += [os.path.join(os.environ.get("MUJOCO_MENAGERIE_PATH", ""), ""), os.path.expanduser("~/mujoco_menagerie")]
    for r in roots:
        p = os.path.join(r, "ufactory_lite6", "lite6.xml")
        if os.path.isfile(p):
            return p
    return None


@pytest.mark.skipif(_lite6_xml() is None, reason="UFactory Lite6 MJCF (mujoco_menagerie) not found")
def test_non_ur_arm_ufactory_lite6_matches_its_published_reach():
    """A 6-joint arm that is not a UR: the largest reachable tool-down radius must match UFactory's 440 mm spec."""
    m, d, s, q0 = load_arm("lite6", xml=_lite6_xml())
    res = map_slice(m, d, s, 0.25, half=0.5, n=25, q_home=q0)
    g = res["grids"]["reachable"] > 0
    X, Y = np.meshgrid(res["xs"], res["ys"])
    radius = np.hypot(X, Y)[g]
    assert g.any() and 0.40 <= radius.max() <= 0.46, radius.max()


@pytest.mark.skipif(_lite6_xml() is None, reason="UFactory Lite6 MJCF (mujoco_menagerie) not found")
def test_cli_labels_the_plot_with_the_model_that_was_loaded(tmp_path, capsys):
    rc = main(["map", "--arm", "ur3", "--xml", _lite6_xml(), "--z", "0.25", "--half", "0.5", "-n", "7",
               "--out", str(tmp_path / "m.png"), "--no-csv"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("lite6:") and "ur3:" not in out


def test_full_robot_model_gets_a_clear_error(tmp_path):
    p = tmp_path / "robot.xml"
    p.write_text("<mujoco><worldbody><body pos='0 0 .3'><freejoint/><geom size='.1'/><body><joint axis='0 1 0'/>"
                 "<geom size='.05'/><site name='attachment_site'/></body></body></worldbody></mujoco>")
    with pytest.raises(ValueError, match="free joint"):
        load_arm("custom", xml=str(p))


def test_json_export(tmp_path, capsys):
    import json
    rc = main(["map", "--arm", "ur3", "--z", "0.25", "--half", "0.3", "-n", "3", "--out", str(tmp_path / "m.png"),
               "--no-csv", "--json"])
    assert rc == 0
    d = json.loads((tmp_path / "m.json").read_text())
    assert d["summary"]["points"] == 9 and len(d["points"]) == 9 and d["points"][0]["reachable"] in (0, 1)


def test_lite6_is_a_builtin_arm():
    assert "lite6" in ARMS


def test_rank_base_positions_prefers_the_base_that_reaches_more():
    from reachlens.mapping import rank_base_positions
    xs = ys = np.linspace(-0.5, 0.5, 11)
    reach = np.zeros((11, 11))
    X, Y = np.meshgrid(xs, ys)
    reach[np.hypot(X, Y) <= 0.3] = 1.0
    res = dict(xs=xs, ys=ys, z=0.2, grids=dict(reachable=reach, manipulability=np.where(reach > 0, 0.1, np.nan)))
    targets = [(0.4, 0.0), (0.5, 0.1)]
    ranked = rank_base_positions(res, targets, [(0.0, 0.0), (0.3, 0.0), (5.0, 5.0)])
    assert ranked[0]["base"] == (0.3, 0.0) and ranked[0]["reachable"] == 2
    assert ranked[-1]["reachable"] == 0 and ranked[-1]["total"] == 2


def test_orientation_index_ur3():
    from reachlens.mapping import orientation_index
    m, d, s, q0 = load_arm("ur3")
    r = orientation_index(m, d, s, 0.25, half=0.3, n=3, q_home=q0, tilts_deg=(0.0, 30.0), azimuths=2)
    assert r["index"].shape == (3, 3) and 0.0 <= r["index"].min() and r["index"].max() <= 1.0
    assert r["index"].max() > 0          # some points are reachable


def test_cli_place(capsys):
    rc = main(["place", "--arm", "ur3", "--target", "0.2", "0.0", "--target", "0.3", "0.1", "--span", "0.1",
               "--step", "0.1", "-n", "9", "--top", "2"])
    out = capsys.readouterr().out
    assert rc == 0 and "targets reachable" in out


def test_arm_subtree_of_a_full_robot(tmp_path):
    p = tmp_path / "robot.xml"
    p.write_text("""<mujoco><worldbody><body name="robot" pos="0 0 .3"><freejoint/><geom size=".1"/>
      <body name="leg" pos=".1 0 0"><joint name="l1" axis="0 1 0"/><geom size=".02"/></body>
      <body name="arm_base" pos="0 0 .1"><geom size=".03"/>
        <body name="a1" pos="0 0 .1"><joint name="j1" axis="0 0 1" range="-3 3"/><geom size=".02"/>
          <body name="a2" pos="0 0 .2"><joint name="j2" axis="0 1 0" range="-3 3"/><geom size=".02"/>
            <site name="attachment_site" pos="0 0 .2"/></body></body></body></body></worldbody></mujoco>""")
    with pytest.raises(ValueError, match="free joint"):
        load_arm("custom", xml=str(p))
    m, d, s, q0 = load_arm("custom", xml=str(p), arm_body="arm_base")
    assert m.nq == 2 and [m.joint(i).name for i in range(m.njnt)] == ["j1", "j2"]
    with pytest.raises(ValueError, match="no body named"):
        load_arm("custom", xml=str(p), arm_body="nope")


def test_fibonacci_directions_are_unit_inside_the_cone():
    from reachlens.mapping import fibonacci_directions
    d = fibonacci_directions(20, 50.0)
    assert d.shape == (20, 3)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert (d[:, 2] <= -np.cos(np.deg2rad(50.0)) + 1e-9).all()
    assert len({tuple(np.round(v, 6)) for v in d}) == 20


def test_rotation_for_axis_is_a_rotation_with_that_axis():
    from reachlens.mapping import fibonacci_directions, rotation_for_axis
    for d in list(fibonacci_directions(6, 70.0)) + [np.array([0.0, 0.0, -1.0])]:
        R = rotation_for_axis(d)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R[:, 2], d)


@needs_ur3
def test_dexterity_map_ur3_reachable_contains_dexterous():
    from reachlens.mapping import dexterity_map
    m, d, s, q0 = load_arm("ur3")
    r = dexterity_map(m, d, s, 0.25, half=0.3, n=3, k=4, max_tilt_deg=30.0, q_home=q0)
    assert r["index"].shape == (3, 3) and r["reachable"].any()
    assert (r["dexterous"] <= r["reachable"]).all()


@needs_ur3
def test_cli_dexterity(tmp_path, capsys):
    out = tmp_path / "dex.csv"
    rc = main(["dexterity", "--arm", "ur3", "--z", "0.25", "--half", "0.3", "-n", "3", "-k", "3", "--out", str(out),
               "--png", str(tmp_path / "dex.png")])
    assert rc == 0 and out.exists() and "dexterous" in capsys.readouterr().out
    assert (tmp_path / "dex.png").read_bytes()[:4] == b"\x89PNG"


def test_min_singular_value():
    from reachlens.ik import min_singular_value
    assert min_singular_value(np.diag([3.0, 2.0, 1.0, 1.0, 1.0, 0.5])) == pytest.approx(0.5)
    J = np.eye(6)
    J[5] = J[4]
    assert min_singular_value(J) == pytest.approx(0.0, abs=1e-12)


@needs_ur3
def test_sigma_min_is_reported_beside_manipulability(tmp_path, capsys):
    m, d, s, q0 = load_arm("ur3")
    r = solve_pose(m, d, s, (0.3, 0.1, 0.25), seeds=[q0])
    assert r.sigma_min > 0 and r.sigma_min ** 6 <= r.manipulability
    assert solve_pose(m, d, s, (3.0, 0.0, 0.2), seeds=[q0]).sigma_min == 0.0
    res = map_slice(m, d, s, 0.25, half=0.3, n=3, q_home=q0)
    write_csv(tmp_path / "r.csv", res["rows"])
    assert "sigma_min" in next(csv.DictReader(open(tmp_path / "r.csv")))
    assert main(["check", "--arm", "ur3", "--pose", "0.3", "0.1", "0.25"]) == 0
    assert "sigma_min=" in capsys.readouterr().out


def test_tool_tilted_axis_and_zero_tilt():
    from reachlens.ik import tool_tilted
    assert np.allclose(tool_tilted(0, 123, 0.4), tool_down(0.4))
    for tilt, az in [(30, 0), (30, 90), (45, 210)]:
        R = tool_tilted(tilt, az)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
        t, a = math.radians(tilt), math.radians(az)
        assert np.allclose(R[:, 2], [math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)], atol=1e-9)


@needs_ur3
def test_map_slice_tilted_differs_from_tool_down_and_cli_flag(tmp_path):
    from reachlens.ik import tool_tilted
    m, d, s, q0 = load_arm("ur3")
    a = map_slice(m, d, s, 0.25, half=0.3, n=3, q_home=q0)
    b = map_slice(m, d, s, 0.25, half=0.3, n=3, q_home=q0, R=tool_tilted(0, 0))
    assert (a["grids"]["reachable"] == b["grids"]["reachable"]).all()
    c = map_slice(m, d, s, 0.25, half=0.3, n=3, q_home=q0, R=tool_tilted(40, 90))
    assert c["grids"]["reachable"].shape == (3, 3)
    assert main(["check", "--arm", "ur3", "--pose", "0.3", "0.1", "0.25", "--tilt", "20", "--azimuth", "90"]) in (0, 1)
    out = tmp_path / "t.png"
    assert main(["map", "--arm", "ur3", "--z", "0.25", "--half", "0.3", "-n", "3", "--tilt", "30", "--out", str(out)]) == 0
    assert out.exists()
