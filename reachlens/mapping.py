"""Sweeping a grid of tool-down poses and collecting per-point results."""
import csv

import numpy as np

from reachlens.ik import solve_pose

FIELDS = ["x", "y", "z", "reachable", "pos_err_m", "ori_err_deg", "manipulability", "sigma_min", "cond",
          "limit_margin", "iters"]


def _best_solution(model, data, site, pos, R, tool_length, seeds, ik_kw):
    """IK from each given seed separately and keep the solution with the best joint-limit margin (then manipulability),
    so the map does not depend on which arm configuration a neighbouring point happened to land in.
    Falls back to random restarts only when no seed converges."""
    best = None
    for sd in (s for s in seeds if s is not None):
        r = solve_pose(model, data, site, pos, R, tool_length=tool_length, seeds=[sd], n_random=0, **ik_kw)
        if r.reachable and (best is None or (r.limit_margin, r.manipulability) > (best.limit_margin, best.manipulability)):
            best = r
    if best is not None:
        return best
    return solve_pose(model, data, site, pos, R, tool_length=tool_length, seeds=[], **ik_kw)


def _solve_row(model, data, site, y, xs, z, R, tool_length, q_home, ik_kw, prev=None):
    """Solve one row of the grid left to right, seeding each point with its left neighbour's solution and the home pose.
    Returns (list of PointResult, last reachable solution)."""
    out = []
    for x in xs:
        r = _best_solution(model, data, site, (x, y, z), R, tool_length, [prev, q_home], ik_kw)
        if r.reachable:
            prev = r.q
        out.append(r)
    return out, prev


_W = {}


def _worker_init(model, site):
    import mujoco
    _W["model"], _W["data"], _W["site"] = model, mujoco.MjData(model), site


def _worker_row(args):
    y, xs, z, R, tool_length, q_home, ik_kw = args
    res, _ = _solve_row(_W["model"], _W["data"], _W["site"], y, xs, z, R, tool_length, q_home, ik_kw)
    return res


def _solve_rows_parallel(model, site, ys, xs, z, R, tool_length, q_home, ik_kw, jobs):
    import multiprocessing as mp
    import os
    try:
        ctx = mp.get_context("fork")
    except ValueError:                      # no fork on this platform: spawn pickles the model instead
        ctx = mp.get_context("spawn")
    jobs = max(1, min(jobs, len(ys), os.cpu_count() or 1))
    with ctx.Pool(jobs, initializer=_worker_init, initargs=(model, site)) as pool:
        return pool.map(_worker_row, [(y, xs, z, R, tool_length, q_home, ik_kw) for y in ys], chunksize=1)


def map_slice(model, data, site, z, half=0.6, n=41, center=(0.0, 0.0), q_home=None, yaw=0.0, tool_length=0.0, jobs=1,
              R=None, **ik_kw):
    """Map an n x n horizontal slice at height z. Each point is solved from its left neighbour's solution and from
    the home pose (best margin wins), then from random seeds if both fail. Returns dict(xs, ys, z, rows, grids).

    R overrides the tool orientation (default tool-down with `yaw`), e.g. ik.tool_tilted(30, 90) for a tilted tool.

    jobs=1 (default) walks the whole grid in one chain, so a row starts from the previous row's last solution.
    jobs>1 solves rows in separate processes, each row starting fresh; the result then does not depend on `jobs`,
    but a few points can land on a different arm configuration than in the single chain (same reachable mask in
    every case we compared, different manipulability / joint-limit margin at those points)."""
    from reachlens.ik import tool_down
    if R is None:
        R = tool_down(yaw)
    xs = np.linspace(center[0] - half, center[0] + half, n)
    ys = np.linspace(center[1] - half, center[1] + half, n)
    if jobs is not None and jobs > 1:
        results = _solve_rows_parallel(model, site, ys, xs, z, R, tool_length, q_home, ik_kw, jobs)
    else:
        results, prev = [], None
        for y in ys:
            row, prev = _solve_row(model, data, site, y, xs, z, R, tool_length, q_home, ik_kw, prev)
            results.append(row)
    rows, g = [], {k: np.full((n, n), np.nan) for k in ("reachable", "manipulability", "sigma_min", "limit_margin", "cond")}
    for j, (y, row) in enumerate(zip(ys, results)):
        for i, (x, r) in enumerate(zip(xs, row)):
            rows.append(dict(x=x, y=y, z=z, reachable=int(r.reachable), pos_err_m=r.pos_err, ori_err_deg=r.ori_err_deg,
                             manipulability=r.manipulability, sigma_min=r.sigma_min, cond=r.cond, limit_margin=r.limit_margin, iters=r.iters))
            g["reachable"][j, i] = float(r.reachable)
            if r.reachable:
                g["manipulability"][j, i] = r.manipulability
                g["sigma_min"][j, i] = r.sigma_min
                g["limit_margin"][j, i] = r.limit_margin
                g["cond"][j, i] = r.cond
    return dict(xs=xs, ys=ys, z=z, rows=rows, grids=g)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in FIELDS})


def write_json(path, res):
    """Summary plus every point, for other tools (same fields as the CSV)."""
    import json
    rows = [{k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else int(r[k])) for k in FIELDS}
            for r in res["rows"]]
    with open(path, "w") as f:
        json.dump({"z": float(res["z"]), "summary": summary(res), "points": rows}, f, indent=1)


def summary(res):
    rows = res["rows"]
    ok = [r for r in rows if r["reachable"]]
    return dict(points=len(rows), reachable=len(ok), success_rate=len(ok) / max(len(rows), 1),
                mean_manipulability=float(np.mean([r["manipulability"] for r in ok])) if ok else 0.0,
                min_sigma_min=float(min((r["sigma_min"] for r in ok), default=0.0)),
                min_limit_margin=float(min((r["limit_margin"] for r in ok), default=0.0)))


def rank_base_positions(res, targets, offsets):
    """Rank candidate base positions for a set of target points (x, y in the current base frame).

    A target is reachable from a base at (bx, by) when the map point at (x - bx, y - by) is reachable (nearest grid
    cell; outside the map counts as unreachable). Same slice height for all targets. Returns a list of dicts
    sorted by reachable count, then mean manipulability: base, reachable, total, mean_manipulability."""
    xs, ys = res["xs"], res["ys"]
    reach, manip = res["grids"]["reachable"], res["grids"]["manipulability"]
    step_x = xs[1] - xs[0] if len(xs) > 1 else 1.0
    step_y = ys[1] - ys[0] if len(ys) > 1 else 1.0
    out = []
    for bx, by in offsets:
        n_ok, ms = 0, []
        for tx, ty in targets:
            rx, ry = tx - bx, ty - by
            i = int(round((rx - xs[0]) / step_x))
            j = int(round((ry - ys[0]) / step_y))
            if 0 <= i < len(xs) and 0 <= j < len(ys) and abs(rx - xs[i]) <= step_x and abs(ry - ys[j]) <= step_y \
                    and reach[j, i] > 0:
                n_ok += 1
                ms.append(float(manip[j, i]))
        out.append(dict(base=(float(bx), float(by)), reachable=n_ok, total=len(targets),
                        mean_manipulability=float(np.mean(ms)) if ms else 0.0))
    out.sort(key=lambda r: (-r["reachable"], -r["mean_manipulability"]))
    return out


def orientation_index(model, data, site, z, half=0.5, n=9, q_home=None, tilts_deg=(0.0, 20.0, 40.0), azimuths=4,
                      tool_length=0.0, **ik_kw):
    """Fraction of tool orientations (tool-down plus tilts in several directions) that reach each grid point.

    Returns dict(xs, ys, z, index) with index[j, i] in 0..1. Tool-down only is tilt 0; each non-zero tilt is tried at
    `azimuths` headings."""
    from reachlens.ik import tool_down
    base = tool_down(0.0)
    rots = [base]
    for t in tilts_deg:
        if t == 0:
            continue
        for k in range(azimuths):
            a, tr = 2 * np.pi * k / azimuths, np.deg2rad(t)
            ax = np.array([np.cos(a), np.sin(a), 0.0])
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rt = np.eye(3) + np.sin(tr) * K + (1 - np.cos(tr)) * (K @ K)
            rots.append(Rt @ base)
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    idx = np.zeros((n, n))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            ok = 0
            for R in rots:
                r = solve_pose(model, data, site, (x, y, z), R, tool_length=tool_length,
                               seeds=[q_home] if q_home is not None else [], **ik_kw)
                ok += int(r.reachable)
            idx[j, i] = ok / len(rots)
    return dict(xs=xs, ys=ys, z=z, index=idx)


def fibonacci_directions(k, max_tilt_deg=60.0):
    """k tool-axis directions spread evenly (by area) over a cone around straight down, by Fibonacci spiral.

    Returns an array (k, 3) of unit vectors; the first is close to straight down, the last is near max_tilt_deg."""
    golden = np.pi * (3.0 - np.sqrt(5.0))
    cmax = np.cos(np.deg2rad(max_tilt_deg))
    out = []
    for i in range(k):
        c = 1.0 - (i + 0.5) / k * (1.0 - cmax)
        s = np.sqrt(max(0.0, 1.0 - c * c))
        out.append((s * np.cos(golden * i), s * np.sin(golden * i), -c))
    return np.array(out)


def rotation_for_axis(d):
    """Rotation whose tool z axis is the unit vector d (x axis chosen horizontal where possible)."""
    d = np.asarray(d, float)
    x = np.cross([0.0, 0.0, 1.0], d)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(d, x), d])


def dexterity_map(model, data, site, z, half=0.5, n=9, k=12, max_tilt_deg=60.0, q_home=None, tool_length=0.0, **ik_kw):
    """Capability-map style summary on one horizontal slice.

    For each grid point, the fraction of k approach directions (Fibonacci cone around straight down) that reach it.
    reachable = at least one direction works; dexterous = all of them do (the two workspace notions of Zacharias et al.).
    Returns dict(xs, ys, z, index, reachable, dexterous, k)."""
    rots = [rotation_for_axis(d) for d in fibonacci_directions(k, max_tilt_deg)]
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    idx = np.zeros((n, n))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            ok = sum(int(solve_pose(model, data, site, (x, y, z), R, tool_length=tool_length,
                                    seeds=[q_home] if q_home is not None else [], **ik_kw).reachable) for R in rots)
            idx[j, i] = ok / len(rots)
    return dict(xs=xs, ys=ys, z=z, index=idx, reachable=idx > 0, dexterous=idx >= 1.0 - 1e-9, k=k)
