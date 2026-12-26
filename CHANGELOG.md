# Changelog

## Unreleased
- The smallest Jacobian singular value (`sigma_min`) is reported beside manipulability: in `check`, the `map` summary line, CSV/JSON points, the JSON summary (`min_sigma_min`) and `PointResult`. It is 0 for unreachable points.
- `dexterity --png FILE` writes a heatmap of the index.

## 0.5.0
- `--tilt DEG` and `--azimuth DEG` (map, check, place, render): map or check a tilted tool axis instead of straight down. Library: `ik.tool_tilted`, `map_slice(..., R=)`. Unit-tested (axis geometry, zero tilt equals tool-down, CLI run on UR3); not compared against a real arm.
- `reachlens dexterity`: for each point on a slice, the share of `-k` approach directions (Fibonacci spiral over a cone of `--max-tilt` degrees around straight down) that reach it; prints how many points are reachable (any direction) and dexterous (all directions), writes a CSV. Library: `dexterity_map`, `fibonacci_directions`, `rotation_for_axis`. Unit-tested. UR3, z=0.25 m, 13x13 window of half-width 0.4 m, 12 directions within 60 deg: 168/169 points reachable, 102/169 dexterous. Tool-down alone reaches only about 0.44 m out; the far corners (0.57 m) are reached only with outward tilts.
- `--arm-body NAME` (with `--xml`): map only that body and its children, fixed in place, so a full robot with a floating base and an arm can be mapped. Unit-tested on a small model.
- `reachlens place --target X Y ...` ranks arm base positions by how many targets they reach (tool-down, one height). `orientation_index` (library) gives the fraction of tool orientations (tool-down plus tilts) that reach each point. Unit-tested.
- `map --json` writes the summary and every point to JSON next to the PNG. `lite6` is a built-in arm name (model still found on disk, not bundled).
- A model with a free joint (a full robot, e.g. Go2 with an arm) now fails with one clear message saying reachlens needs an arm-only MJCF, instead of failing later or giving wrong numbers.
- `volume --mark X Y Z LABEL` (repeatable) draws labelled stars in the 3D page, like `map --mark` in 2D. Used to show where a cube sits for three arm mount heights.

## 0.4.0
- Checked on a non-UR arm: UFactory Lite6 (mujoco_menagerie, loaded with `--xml`). A tool-down map at z=0.25 m reaches out to 0.44 m, matching UFactory's published 440 mm reach, and the C++ and Python solvers give the same reachable mask (548 of 961 points; 0.50 s against 4.18 s). A test pins the radius, and CI fetches the Lite6 model.
- Optional C++ core (`reachlens._fast`, built by `pip install --no-build-isolation .` when pybind11, a compiler and the MuJoCo headers are present). It runs the damped-least-squares refine loop through the MuJoCo C API on the same model and data. A 41x41 UR3 map went from 18.4 s to 1.5 s (12.6x, one process, same reachable mask). Without it, or with `REACHLENS_NO_CPP=1`, the pure Python solver runs as before.
- `tests/test_fast.py` compares the C++ and Python refine loops call by call (iterations equal, joint angles and error within 1e-6) and checks that a map is identical either way.

## 0.3.0
- `pip install .` (or `pip install git+https://github.com/darshmenon/reachlens`) works in a clean virtualenv: `reachlens check`, `map`, `volume` and `render` were run from one with no ROS or other workspace on `PYTHONPATH`.
- Model lookup: `$REACHLENS_MODELS` takes one or more folders and finds `ur3` and `ur5e` under common layouts. The error for a missing model now lists what was tried and the three ways to fix it.
- `map` is about 3x faster in one process: the orientation error no longer calls `np.cross`, which was about 60% of the run time. The output is bit-identical to 0.2.0.
- `map --jobs N` solves rows in parallel (4 jobs: about 9x faster than 0.2.0 on a 31x31 UR3 grid). The result does not depend on N and has the same reachable mask, but a few points can pick a different arm configuration than the single chain, so `--jobs 1` stays the default.
- `reachlens --version`.
- GitHub Actions: installs the package on Python 3.10, fetches the UR3 and UR5e models, renders with OSMesa and runs the whole test suite. `REACHLENS_REQUIRE_MODELS=1` makes a missing model fail the build instead of skipping tests.

## 0.2.0
- `reachlens volume`: self-contained interactive 3D HTML of the reachable workspace (rotate, zoom, z-range sliders, colour by manipulability, joint-limit margin or height).
- `reachlens render`: MuJoCo offscreen PNG of the arm at the IK solution for a pose, with the tool and an optional hole fixture.
- `reachlens sweep-gif`: GIF of a peg-in-hole approach (hover, descend, spiral, re-centre, insert), IK solved frame by frame.
- Pillow is now a dependency.

## 0.1.0
- `reachlens map`: sweep a horizontal grid of tool-down poses, damped-least-squares IK per point, heatmap PNG (IK success, Yoshikawa manipulability, joint-limit margin) plus a CSV.
- `reachlens check --pose X Y Z`: IK for one pose with the solution, manipulability, condition number and margin; exit 1 if unreachable.
- `--tool-length` so poses name the tool tip (a 60 mm peg) instead of the wrist flange; `--mark` to pin a point such as a hole on the map.
- UR3 and UR5e supported out of the box (models are found on disk, never bundled; `--xml` or `$REACHLENS_<ARM>_XML` to point elsewhere).
- Out-of-reach points are rejected with a provable chain-length bound before any IK runs.
- `examples/peg_in_hole_ur3.py`: checks that a UR3 peg-in-hole hole, hover pose and spiral-search area are reachable.
