"""Stage 2t -- blind per-brain cutting-tilt (rotX, rotY) search.

The slicing tilt is two per-brain constants shared by every section.  Until
now they came from the recovered ABBA parameters -- the last input derived
from the manual workflow.  This stage finds them from the data alone, so a
brain with no ABBA history can be processed.

Method: coarse TILT_COARSE_STEP_DEG grid over +-TILT_RANGE_DEG on both axes,
then a TILT_REFINE_STEP_DEG refine in a +-TILT_REFINE_BOX_DEG box around the
coarse argmax.  The objective per candidate tilt is the s02 brain-level score:
monotonic-DP total MI over all sections, computed with s02's own machinery
(imported from s02_pose_search -- single source of truth for scoring and
plane preparation; the regression gate below pins it).

Design rests on the 2026-08-12 tilt diagnostics on the validation brains:
the objective resolves rotY to ~2 deg and has a broad argmax on rotX
~10 deg from the human's setting; the end-to-end cost of
searching with the raw objective is 160-190 um vs the 152 um ABBA-tilt
baseline (failure >1000 um) -- inside tolerance, so no objective
normalization, and 5/2-deg precision is enough.

BLINDNESS: the search never reads the ABBA parameters.  Where they AND a
production s02 pose.json exist, they are used AFTER the search as a
validation bolt-on: (a) the objective evaluated at the ABBA tilt must equal
the production DP total exactly (regression gate on the shared machinery),
(b) the found-tilt delta vs ABBA is reported.  Neither influences the result.

Writes runs/<brain>/s02t/tilt.json + QC_s02t_tilt.png.  Nothing downstream
consumes tilt.json yet -- integration is a separate step with its own gate.

Usage:
  section2atlas stage s02t <brain>
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np                                                 # noqa: E402

from section2atlas import config as cfg  # noqa: E402
from section2atlas.core import io as cio  # noqa: E402
from section2atlas.stages import s02_pose_search as s2  # noqa: E402

H, W = cfg.CANVAS_HW


def evaluate(srch, vol, rx_deg, ry_deg):
    """Brain-level objective at one tilt: monotonic-DP total MI."""
    srch.set_tilt(vol, math.radians(rx_deg), math.radians(ry_deg))
    S, _ = srch.surfaces(quiet=True)
    P = S.max(axis=2)
    gap = max(1, int(np.ceil(cfg.Z_GAP_MIN_MM / cfg.Z_STEP_MM - 1e-9)))
    mono_iz = s2.monotonic_assign(P, gap)
    poses = []
    for i in range(srch.sec.n):
        iz = mono_iz[i]
        it = int(S[i, iz].argmax())
        poses.append(dict(frame=i, z_mm=float(s2.ZS[iz]),
                          theta_deg=float(s2.THETAS[it]),
                          mi=float(P[i, iz])))
    return float(sum(p["mi"] for p in poses)), poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    a = ap.parse_args()
    t0 = time.time()

    s01 = cfg.stage_dir(a.brain, "s01")
    mf = json.loads((s01 / "manifest.json").read_text(encoding="utf-8"))
    sec = s2.Sections.load(s01, mf)
    vol = cio.load_atlas(mf["age"])
    with s2.Searcher(sec, len(s2.ZS), min(sec.n, 12)) as srch:
        search(a, t0, s01, mf, vol, srch)


def search(a, t0, s01, mf, vol, srch):
    n = srch.sec.n

    # ---- validation bolt-on, part (a): pin the machinery to production s02.
    # Runs BEFORE the search to fail fast; the search itself never sees the
    # ABBA tilt or this number.
    gate = "unavailable (no tilt in sections.csv or no production pose.json)"
    abba = ((mf["rotX_deg"], mf["rotY_deg"])
            if mf.get("rotX_deg") is not None else None)
    pose_p = cfg.stage_dir(a.brain, "s02") / "pose.json"
    if abba is not None and pose_p.exists():
        prod = json.loads(pose_p.read_text(encoding="utf-8"))
        # comparable only if that pose.json was itself produced at the ABBA
        # tilt AND on the current s01 ingest -- otherwise a mismatch means
        # stale inputs, not diverged machinery
        stale = ((s01 / "sections.npz").stat().st_mtime
                 > pose_p.stat().st_mtime)
        at_abba = (math.isclose(prod["summary"]["rotX_deg"], abba[0],
                                abs_tol=1e-9)
                   and math.isclose(prod["summary"]["rotY_deg"], abba[1],
                                    abs_tol=1e-9))
        if stale or not at_abba:
            gate = ("skipped: existing pose.json is "
                    + ("older than the current s01 ingest" if stale
                       else "not an ABBA-tilt run") + " -- not comparable")
            print(f"regression gate {gate}", flush=True)
        else:
            prod_total = float(sum(r["mi"] for r in prod["sections"]))
            dp_abba, _ = evaluate(srch, vol, *abba)
            if not math.isclose(dp_abba, prod_total, rel_tol=1e-9):
                raise RuntimeError(
                    f"REGRESSION GATE FAILED: objective at the ABBA tilt is "
                    f"{dp_abba!r} but production pose.json totals "
                    f"{prod_total!r} -- evaluate() no longer reproduces "
                    f"s02's search")
            gate = (f"PASSED (objective at ABBA tilt = production total "
                    f"{prod_total:.4f})")
            print(f"regression gate {gate}", flush=True)

    # ---- coarse grid (blind) --------------------------------------------------
    gx = np.arange(-cfg.TILT_RANGE_DEG, cfg.TILT_RANGE_DEG + 1e-9,
                   cfg.TILT_COARSE_STEP_DEG)
    print(f"{a.brain}: coarse tilt grid {len(gx)}x{len(gx)} "
          f"({cfg.TILT_COARSE_STEP_DEG:.0f} deg step, +-"
          f"{cfg.TILT_RANGE_DEG:.0f} deg), objective = DP total MI over "
          f"{n} sections", flush=True)
    evals = {}          # (rx, ry) -> dp ; search points only
    poses_at = {}
    for ry in gx:
        for rx in gx:
            dp, poses = evaluate(srch, vol, float(rx), float(ry))
            evals[(float(rx), float(ry))] = dp
            poses_at[(float(rx), float(ry))] = poses
        row = {k: v for k, v in evals.items() if k[1] == float(ry)}
        bx = max(row, key=row.get)
        print(f"  row rotY {ry:+5.0f}: best rotX {bx[0]:+5.0f} "
              f"(dp {row[bx]:.4f})  [{time.time()-t0:.0f} s]", flush=True)
    c_star = max(evals, key=evals.get)
    edge = (abs(c_star[0]) >= cfg.TILT_RANGE_DEG - 1e-9
            or abs(c_star[1]) >= cfg.TILT_RANGE_DEG - 1e-9)
    coarse = [[k[0], k[1], v] for k, v in evals.items()]
    print(f"coarse argmax ({c_star[0]:+.0f}, {c_star[1]:+.0f}) "
          f"dp {evals[c_star]:.4f}" + ("  ** ON GRID EDGE **" if edge else ""),
          flush=True)
    if edge:
        print("WARNING: coarse argmax sits on the grid boundary -- the true "
              "tilt may lie outside +-{:.0f} deg; widen TILT_RANGE_DEG and "
              "re-run before trusting tilt.json".format(cfg.TILT_RANGE_DEG),
              flush=True)

    # ---- refine box (blind) ---------------------------------------------------
    off = np.arange(-cfg.TILT_REFINE_BOX_DEG, cfg.TILT_REFINE_BOX_DEG + 1e-9,
                    cfg.TILT_REFINE_STEP_DEG)
    refine = []
    for oy in off:
        for ox in off:
            k = (float(c_star[0] + ox), float(c_star[1] + oy))
            if k not in evals:
                dp, poses = evaluate(srch, vol, *k)
                evals[k] = dp
                poses_at[k] = poses
            refine.append([k[0], k[1], evals[k]])
    star = max(evals, key=evals.get)
    print(f"refined argmax ({star[0]:+.0f}, {star[1]:+.0f}) "
          f"dp {evals[star]:.4f}  [{len(evals)} evaluations, "
          f"{time.time()-t0:.0f} s]", flush=True)

    # ---- validation bolt-on, part (b): delta vs ABBA --------------------------
    validation = None
    if abba is not None:
        validation = dict(abba_rotX_deg=abba[0], abba_rotY_deg=abba[1],
                          d_rotX_deg=round(star[0] - abba[0], 1),
                          d_rotY_deg=round(star[1] - abba[1], 1))
        print(f"vs ABBA (validation only): found ({star[0]:+.0f}, "
              f"{star[1]:+.0f}) vs ABBA ({abba[0]:+.1f}, {abba[1]:+.1f}), "
              f"delta ({validation['d_rotX_deg']:+.1f}, "
              f"{validation['d_rotY_deg']:+.1f}) deg -- measured end-to-end "
              f"cost of such deltas on the validation brains: tens of um",
              flush=True)

    out = cfg.stage_dir(a.brain, "s02t")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        brain=a.brain, age=mf["age"],
        tilt_from="blind grid search on the s02 objective (s02t)",
        rotX_deg=star[0], rotY_deg=star[1],
        rotX_rad=math.radians(star[0]), rotY_rad=math.radians(star[1]),
        objective=evals[star],
        coarse=dict(step_deg=cfg.TILT_COARSE_STEP_DEG,
                    range_deg=cfg.TILT_RANGE_DEG, grid=sorted(coarse)),
        refine=dict(step_deg=cfg.TILT_REFINE_STEP_DEG,
                    box_deg=cfg.TILT_REFINE_BOX_DEG, grid=sorted(refine)),
        argmax_on_edge=bool(edge),
        regression_gate=gate,
        validation=validation,
        sections_at_found=poses_at[star],
        n_evals=len(evals),
        secs=round(time.time() - t0, 1))
    (out / "tilt.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    qc(meta, gx, c_star, star, evals, out)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def qc(meta, gx, c_star, star, evals, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2))
    ab = meta["validation"]
    hs = cfg.TILT_COARSE_STEP_DEG / 2.0

    # coarse heatmap
    Z = np.array([[evals[(float(rx), float(ry))] for rx in gx] for ry in gx])
    ax = axes[0, 0]
    im = ax.imshow(Z, origin="lower", cmap="Blues",
                   extent=(gx[0] - hs, gx[-1] + hs, gx[0] - hs, gx[-1] + hs))
    ax.add_patch(patches.Rectangle(
        (c_star[0] - cfg.TILT_REFINE_BOX_DEG, c_star[1] - cfg.TILT_REFINE_BOX_DEG),
        2 * cfg.TILT_REFINE_BOX_DEG, 2 * cfg.TILT_REFINE_BOX_DEG,
        fill=False, ls="--", lw=1.2, ec="#757575"))
    ax.plot(*star, marker="*", ms=17, mfc="#1a1a1a", mec="white", mew=1.0,
            ls="none", label="found tilt")
    if ab:
        ax.plot(ab["abba_rotX_deg"], ab["abba_rotY_deg"], "X", ms=11,
                color="#00acc1", label="ABBA (validation only)")
    ax.set_xlabel("rotX (deg)")
    ax.set_ylabel("rotY (deg)")
    ax.set_title(f"coarse grid, {cfg.TILT_COARSE_STEP_DEG:.0f} deg step "
                 f"(dashed = refine box)", fontsize=10, loc="left")
    ax.legend(fontsize=8.5, loc="lower left")
    fig.colorbar(im, ax=ax, shrink=0.85, label="DP total MI")

    # refine heatmap
    off = np.arange(-cfg.TILT_REFINE_BOX_DEG, cfg.TILT_REFINE_BOX_DEG + 1e-9,
                    cfg.TILT_REFINE_STEP_DEG)
    rxs = [float(c_star[0] + o) for o in off]
    rys = [float(c_star[1] + o) for o in off]
    Zr = np.array([[evals[(rx, ry)] for rx in rxs] for ry in rys])
    hr = cfg.TILT_REFINE_STEP_DEG / 2.0
    ax = axes[0, 1]
    im = ax.imshow(Zr, origin="lower", cmap="Blues",
                   extent=(rxs[0] - hr, rxs[-1] + hr, rys[0] - hr,
                           rys[-1] + hr))
    ax.plot(*star, marker="*", ms=17, mfc="#1a1a1a", mec="white", mew=1.0,
            ls="none")
    ax.set_xlabel("rotX (deg)")
    ax.set_ylabel("rotY (deg)")
    ax.set_title(f"refine box, {cfg.TILT_REFINE_STEP_DEG:.0f} deg step",
                 fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.85, label="DP total MI")

    # 1-D slices through the argmax
    for ci, axis in enumerate(("rotX", "rotY")):
        ax = axes[1, ci]
        if axis == "rotX":
            cs = [(float(rx), c_star[1]) for rx in gx]
            rs = [(rx, star[1]) for rx in rxs]
            found_v, abba_v = star[0], (ab["abba_rotX_deg"] if ab else None)
        else:
            cs = [(c_star[0], float(ry)) for ry in gx]
            rs = [(star[0], ry) for ry in rys]
            found_v, abba_v = star[1], (ab["abba_rotY_deg"] if ab else None)
        ax.plot([k[0] if axis == "rotX" else k[1] for k in cs],
                [evals[k] for k in cs], "o-", color="#0072B2",
                label="coarse slice")
        ax.plot([k[0] if axis == "rotX" else k[1] for k in rs],
                [evals[k] for k in rs if k in evals], "o-", color="#E69F00",
                ms=4, label="refine slice")
        ax.axvline(found_v, color="#1a1a1a", lw=0.9, ls=":")
        if abba_v is not None:
            ax.axvline(abba_v, color="#00acc1", lw=1.2, ls="--", alpha=0.8)
        ax.set_xlabel(f"{axis} (deg)")
        ax.set_ylabel("DP total MI")
        ax.set_title(f"objective along {axis} through the argmax "
                     f"(cyan = ABBA, validation only)", fontsize=10,
                     loc="left")
        ax.grid(alpha=0.25, lw=0.5)
        if ci == 0:
            ax.legend(fontsize=8.5)

    txt = (f"found tilt: rotX {star[0]:+.0f}, rotY {star[1]:+.0f} deg  |  "
           f"objective {meta['objective']:.4f}  |  {meta['n_evals']} "
           f"evaluations, {meta['secs']:.0f} s  |  gate: "
           f"{meta['regression_gate']}")
    if ab:
        txt += (f"\ndelta vs ABBA (validation only): "
                f"({ab['d_rotX_deg']:+.1f}, {ab['d_rotY_deg']:+.1f}) deg -- "
                f"measured end-to-end cost of such deltas on the "
                f"validation brains: "
                f"160-190 um vs the 152 um ABBA-tilt baseline (failure "
                f">1000 um)")
    if meta["argmax_on_edge"]:
        txt += "\nWARNING: coarse argmax on the grid edge -- widen the range"
    fig.suptitle(
        f"s02t tilt search -- {meta['brain']} ({meta['age']})  |  blind "
        f"(rotX, rotY) grid on the s02 objective (monotonic-DP total MI); "
        f"the search never sees the ABBA tilt\n{txt}",
        fontsize=10, x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out / "QC_s02t_tilt.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
