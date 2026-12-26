import argparse
import os
import sys

import numpy as np

from reachlens.arms import ARMS, ArmNotFound, load_arm
from reachlens.ik import solve_pose, tool_down, tool_tilted
from reachlens.mapping import map_slice, rank_base_positions, summary, write_csv, write_json


def _add_common(p):
    p.add_argument("--arm", choices=sorted(ARMS), default="ur3")
    p.add_argument("--xml", help="MJCF path (overrides the lookup; needs a tool site)")
    p.add_argument("--arm-body", help="with --xml: map only this body and its children, fixed in place "
                                      "(for a full robot with a floating base that carries an arm)")
    p.add_argument("--site", help="tool site name (default attachment_site)")
    p.add_argument("--yaw", type=float, default=0.0, help="tool yaw about the vertical, rad")
    p.add_argument("--tilt", type=float, default=0.0, help="tilt the tool axis this many degrees away from straight down")
    p.add_argument("--azimuth", type=float, default=0.0, help="direction of the tilt, degrees from +x (with --tilt)")
    p.add_argument("--tool-length", type=float, default=0.0,
                   help="tool tip distance beyond the site along the tool z axis, m (e.g. 0.06 for a peg)")


def _rot(a):
    return tool_tilted(a.tilt, a.azimuth, a.yaw)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reachlens", description="Reachability and IK-success maps for arms (MuJoCo).")
    from reachlens import __version__
    ap.add_argument("--version", action="version", version=f"reachlens {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("map", help="map a horizontal slice of tool-down poses")
    _add_common(m)
    m.add_argument("--z", type=float, help="slice height in m (default per arm)")
    m.add_argument("--half", type=float, help="half-width of the xy window in m (default per arm)")
    m.add_argument("-n", type=int, default=41, help="grid points per side")
    m.add_argument("--out", default="reach.png", help="heatmap PNG; a CSV with the same name is written next to it")
    m.add_argument("--no-csv", action="store_true")
    m.add_argument("--json", action="store_true", help="also write a JSON file (summary and all points) next to the PNG")
    m.add_argument("-j", "--jobs", type=int, default=1,
                   help="worker processes (rows solved independently; default 1 = one chain over the whole grid, "
                        "identical to 0.2.0). Same reachable mask, a few points may pick another arm configuration")
    m.add_argument("--mark", nargs=3, action="append", metavar=("X", "Y", "LABEL"), default=[],
                   help="mark a point on the map (repeatable), e.g. --mark 0.28 0.14 hole")
    c = sub.add_parser("check", help="IK for one tool-down pose; exit 1 if unreachable")
    _add_common(c)
    c.add_argument("--pose", nargs=3, type=float, metavar=("X", "Y", "Z"), required=True)
    v = sub.add_parser("volume", help="interactive 3D HTML of the reachable workspace (z slices stacked)")
    _add_common(v)
    v.add_argument("--zmin", type=float, help="lowest slice in m (default per arm)")
    v.add_argument("--zmax", type=float, help="highest slice in m")
    v.add_argument("--slices", type=int, default=7)
    v.add_argument("--half", type=float)
    v.add_argument("-n", type=int, default=25, help="grid points per side per slice")
    v.add_argument("--out", default="reach3d.html")
    v.add_argument("--mark", nargs=4, action="append", metavar=("X", "Y", "Z", "LABEL"), default=[],
                   help="mark a point in the 3D page (repeatable), e.g. --mark 0.5 0 -0.25 cube")
    pl = sub.add_parser("place", help="rank arm base positions by how many target points they reach (tool-down, one height)")
    _add_common(pl)
    pl.add_argument("--target", nargs=2, type=float, action="append", metavar=("X", "Y"), required=True,
                    help="target point in the current base frame (repeatable)")
    pl.add_argument("--z", type=float, help="target height in m (default per arm)")
    pl.add_argument("--span", type=float, default=0.5, help="candidate bases lie within +/- span m of the origin")
    pl.add_argument("--step", type=float, default=0.1, help="candidate spacing in m")
    pl.add_argument("-n", type=int, default=21, help="map grid points per side")
    pl.add_argument("--top", type=int, default=5)
    dx = sub.add_parser("dexterity", help="share of approach directions that reach each point on one slice "
                                           "(reachable = any direction, dexterous = all)")
    _add_common(dx)
    dx.add_argument("--z", type=float, help="slice height in m (default per arm)")
    dx.add_argument("--half", type=float, help="half-width of the xy window in m (default per arm)")
    dx.add_argument("-n", type=int, default=15, help="grid points per side")
    dx.add_argument("-k", type=int, default=12, help="approach directions per point")
    dx.add_argument("--max-tilt", type=float, default=60.0, help="widest tilt from straight down, degrees")
    dx.add_argument("--out", default="dexterity.csv", help="CSV with x, y, z, index per point")
    dx.add_argument("--png", help="also write a heatmap of the index to this PNG")
    r = sub.add_parser("render", help="render the arm at the IK solution for one tool-down pose (PNG)")
    _add_common(r)
    r.add_argument("--pose", nargs=3, type=float, metavar=("X", "Y", "Z"), required=True)
    r.add_argument("--out", default="pose.png")
    r.add_argument("--size", nargs=2, type=int, default=[800, 600], metavar=("W", "H"))
    r.add_argument("--hole", nargs=3, type=float, metavar=("X", "Y", "Z"), help="also draw a hole fixture (top face centre)")
    g = sub.add_parser("sweep-gif", help="GIF of the arm hovering, descending, spiralling and inserting at a hole")
    _add_common(g)
    g.add_argument("--hole", nargs=3, type=float, metavar=("X", "Y", "Z"), default=[0.28, 0.14, 0.12],
                   help="hole top face centre, arm base frame (default: the UR3 peg-in-hole example)")
    g.add_argument("--hover", type=float, default=0.03)
    g.add_argument("--depth", type=float, default=0.03)
    g.add_argument("--spiral-radius", type=float, default=0.006)
    g.add_argument("--out", default="sweep.gif")
    g.add_argument("--size", nargs=2, type=int, default=[640, 480], metavar=("W", "H"))
    g.add_argument("--fps", type=int, default=12)
    a = ap.parse_args(argv)
    try:
        model, data, site, q0 = load_arm(a.arm, a.xml, a.site, a.arm_body)
    except (ArmNotFound, ValueError) as e:
        print(f"reachlens: {e}", file=sys.stderr)
        return 2

    if a.cmd == "check":
        r = solve_pose(model, data, site, a.pose, _rot(a), tool_length=a.tool_length, seeds=[q0])
        print(f"{'REACHABLE' if r.reachable else 'UNREACHABLE'}  pos_err={r.pos_err * 1e3:.2f} mm  "
              f"ori_err={r.ori_err_deg:.2f} deg")
        if r.reachable:
            print(f"manipulability={r.manipulability:.4f}  sigma_min={r.sigma_min:.4f}  cond={r.cond:.1f}  limit_margin={r.limit_margin:.2f}")
            print("q = [" + ", ".join(f"{v:.4f}" for v in r.q) + "]")
        return 0 if r.reachable else 1

    spec = ARMS.get(a.arm)
    if a.cmd == "dexterity":
        from reachlens.mapping import dexterity_map
        z = a.z if a.z is not None else (spec.default_z if spec else 0.3)
        half = a.half if a.half is not None else (spec.default_range if spec else 0.8)
        res = dexterity_map(model, data, site, z, half=half, n=a.n, k=a.k, max_tilt_deg=a.max_tilt, q_home=q0,
                            tool_length=a.tool_length)
        import csv as _csv
        with open(a.out, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["x", "y", "z", "index"])
            for j, y in enumerate(res["ys"]):
                for i, x in enumerate(res["xs"]):
                    w.writerow([f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", f"{res['index'][j, i]:.3f}"])
        pts = res["index"].size
        print(f"z={z:.2f} m, {a.k} directions within {a.max_tilt:.0f} deg of down: "
              f"{int(res['reachable'].sum())}/{pts} points reachable, {int(res['dexterous'].sum())}/{pts} dexterous")
        print(f"wrote {a.out}")
        if a.png:
            from reachlens.plot import plot_dexterity
            label = os.path.splitext(os.path.basename(a.xml))[0] if a.xml else a.arm
            plot_dexterity(res, label, a.png, max_tilt_deg=a.max_tilt)
            print(f"wrote {a.png}")
        return 0
    if a.cmd == "place":
        z = a.z if a.z is not None else (spec.default_z if spec else 0.3)
        reach = (spec.default_range if spec else 0.8)
        far = max(max(abs(x), abs(y)) for x, y in a.target) + a.span
        res = map_slice(model, data, site, z, half=max(reach * 1.2, 0.3), n=a.n, q_home=q0, yaw=a.yaw, R=_rot(a),
                        tool_length=a.tool_length)
        cand = np.arange(-a.span, a.span + 1e-9, a.step)
        ranked = rank_base_positions(res, [tuple(t) for t in a.target], [(bx, by) for bx in cand for by in cand])
        for r in ranked[:a.top]:
            print(f"base ({r['base'][0]:+.2f}, {r['base'][1]:+.2f}) m: {r['reachable']}/{r['total']} targets reachable, "
                  f"mean manipulability {r['mean_manipulability']:.4f}")
        return 0 if ranked and ranked[0]["reachable"] == ranked[0]["total"] else 1
    name = os.path.splitext(os.path.basename(a.xml))[0] if a.xml else a.arm      # label by the model actually loaded
    if a.cmd == "volume":
        from reachlens.volume import sample_volume, write_html
        z0 = a.zmin if a.zmin is not None else (spec.default_z - 0.2 if spec else 0.1)
        z1 = a.zmax if a.zmax is not None else (spec.default_z + 0.3 if spec else 0.6)
        half = a.half if a.half is not None else (spec.default_range if spec else 0.8)
        cols = sample_volume(model, data, site, q0, np.linspace(z0, z1, a.slices), half, a.n,
                             tool_length=a.tool_length, yaw=a.yaw)
        info = write_html(cols, name, a.out, a.n, marks=[(float(x), float(y), float(z), lab) for x, y, z, lab in a.mark])
        print(f"{name}: {info['reachable']}/{info['points']} poses reachable over z={z0:.2f}..{z1:.2f} m")
        print(f"wrote {a.out} ({info['bytes'] / 1e3:.0f} kB, self-contained)")
        return 0
    if a.cmd == "render":
        from reachlens.render import render_pose
        r = solve_pose(model, data, site, a.pose, _rot(a), tool_length=a.tool_length, seeds=[q0])
        if not r.reachable:
            print(f"UNREACHABLE  pos_err={r.pos_err * 1e3:.2f} mm; nothing rendered")
            return 1
        render_pose(model, data, r.q, a.out, width=a.size[0], height=a.size[1], tool_length=a.tool_length,
                    site=site, target=a.pose, hole_top=a.hole)
        print(f"wrote {a.out}")
        return 0
    if a.cmd == "sweep-gif":
        from reachlens.render import sweep_gif
        try:
            _, n = sweep_gif(model, data, site, q0, a.hole, a.tool_length or 0.06, a.out, width=a.size[0],
                             height=a.size[1], fps=a.fps, hover=a.hover, depth=a.depth, spiral_r=a.spiral_radius,
                             yaw=a.yaw)
        except ValueError as e:
            print(f"reachlens: {e}", file=sys.stderr)
            return 1
        print(f"wrote {a.out} ({n} frames)")
        return 0

    from reachlens.plot import plot_slice
    z = a.z if a.z is not None else (spec.default_z if spec else 0.3)
    half = a.half if a.half is not None else (spec.default_range if spec else 0.8)
    res = map_slice(model, data, site, z, half=half, n=a.n, q_home=q0, yaw=a.yaw, R=_rot(a), tool_length=a.tool_length,
                    jobs=a.jobs)
    s = summary(res)
    plot_slice(res, name, a.out, s, marks=[(float(x), float(y), l) for x, y, l in a.mark])
    print(f"{name}: {s['reachable']}/{s['points']} poses reachable ({s['success_rate']:.1%}) at z={z:.2f} m, "
          f"mean manipulability {s['mean_manipulability']:.4f}, min sigma_min {s['min_sigma_min']:.4f}, "
          f"min limit margin {s['min_limit_margin']:.2f}")
    print(f"wrote {a.out}")
    if not a.no_csv:
        csv_path = os.path.splitext(a.out)[0] + ".csv"
        write_csv(csv_path, res["rows"])
        print(f"wrote {csv_path}")
    if a.json:
        json_path = os.path.splitext(a.out)[0] + ".json"
        write_json(json_path, res)
        print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
