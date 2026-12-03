"""Stage 4 -- per-section QC gate: catch registration failures WITHOUT ground
truth, from the diagnostics s01-s03 already recorded.

No single score works.  Measured on P14_brain2: elastix NCC and raw MI
both rank a healthy section (frame 11, 220 um) BELOW the two true failures
(frames 5/6, ~1.9 mm) -- any one-number threshold either misses failures or
false-alarms.  What does separate the failures is a CONJUNCTION:

  A. the search behaved inconsistently on them
     A1  the monotonic DP overrode the section's own best z by > 2 mm
         (failures: 3.1 / 7.2 mm; worst healthy override: 1.6 mm)
     A2  theta clamped at the +-45 deg contract-window edge
     A3  the full-circle verifier prefers a theta OUTSIDE the window
  B. and the section lacks the evidence to anchor itself
     B1  tissue area < 70 % of the chosen atlas plane's area
         (incomplete sections 0.42-0.59; complete ones 0.82-0.97)
     B2  MI did not resolve theta (flat rotation profile, s02 took the
         dorsal-up prior 0 deg) -- no rotation evidence, not an
         inconsistency: a healthy partial section with it alone passes
         (P14_brain2 frame 7, 162 um vs the human)

  flag = ver_flag  or  field_check < 0.99  or  empty chosen plane
         or  growth > 1.4  or  (any A  and  any B)

The conjunction is the false-positive protection: physically small or
incomplete sections that nevertheless searched consistently (B without A)
pass; a clamped theta on a complete, well-anchored section (A without B)
passes too.  MI, NCC and the z-profile shape are recorded in qc.json but gate
nothing (shape metrics were measured and do not separate on this brain).

growth (s03: registered footprint / pose footprint) is a hard flag on its own:
elastix inflating a section means it covered atlas tissue the section does
not have, and the readout then assigns regions the section does not contain.
Measured on P7_brain1: complete sections 1.08-1.25, unmasked partial
pieces 1.70-2.87, sections with a ragged tissue mask 1.46-1.77.

Validation bolt-on: when s03 recorded per-section error vs the human's
registration (err_um), the gate is scored against failure = err >= 1000 um.
The gate itself never reads any ground truth.

Usage:
  section2atlas stage s04 <brain>
"""
import argparse
import json
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np                                                 # noqa: E402

from section2atlas import config as cfg  # noqa: E402
from section2atlas.core import io as cio  # noqa: E402

from section2atlas import abba_reslice as ar  # noqa: E402

H, W = cfg.CANVAS_HW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    a = ap.parse_args()
    t0 = time.time()

    mf = json.loads((cfg.stage_dir(a.brain, "s01") / "manifest.json")
                    .read_text(encoding="utf-8"))
    pose = json.loads((cfg.stage_dir(a.brain, "s02") / "pose.json")
                      .read_text(encoding="utf-8"))
    ref = json.loads((cfg.stage_dir(a.brain, "s03") / "refine.json")
                     .read_text(encoding="utf-8"))
    params = cio.load_tilt(a.brain)
    n = len(pose["sections"])
    num = {s["frame"]: s["order"] for s in mf["sections"]}

    # tissue area of the chosen atlas plane, per section (the only signal not
    # already on disk; same slice call as s02)
    vol = cio.load_atlas(mf["age"])
    mm2_px = (cfg.CANVAS_UM / 1000.0) ** 2
    plane_mm2 = []
    for r in pose["sections"]:
        p = ar.slice_atlas(vol, params["rotationX_rad"],
                           params["rotationY_rad"], float(r["z_mm"]),
                           out_shape=(H, W), out_px_um=cfg.CANVAS_UM)
        plane_mm2.append(float((p > 0).sum()) * mm2_px)
    del vol

    rows = []
    for i, (pr, rr) in enumerate(zip(pose["sections"], ref["sections"])):
        area = mf["sections"][i]["area_mm2"]
        pl = plane_mm2[i]
        ratio = area / pl if pl > 0 else 0.0
        dp_gap = abs(pr["z_mm"] - pr["z_raw_mm"])
        edge = abs(pr["theta_deg"]) >= cfg.THETA_WINDOW_DEG - 1e-9
        verout = pr["ver_outside_margin"] or 0.0

        anomalies = []
        if dp_gap > cfg.QC_DP_GAP_MM:
            anomalies.append(f"DP z-override {dp_gap:.1f} mm "
                             f"> {cfg.QC_DP_GAP_MM:.1f}")
        if edge:
            anomalies.append(f"theta clamped at {pr['theta_deg']:+.0f} deg "
                             "(window edge)")
        if verout > 0:
            anomalies.append(f"verifier prefers {pr['ver_theta_global']:+.0f} "
                             f"deg outside window (margin {verout:.3f})")
        weak = []
        if ratio < cfg.QC_AREA_RATIO_MIN:
            weak.append(f"tissue {ratio:.0%} of atlas plane "
                        f"< {cfg.QC_AREA_RATIO_MIN:.0%}")
        if not pr["theta_resolved"]:
            weak.append(f"theta unresolved: flat MI rotation profile "
                        f"(contrast {pr['theta_contrast']:.2f} < "
                        f"{cfg.THETA_CONTRAST_MIN}), 0 deg by the dorsal-up "
                        f"prior")
        hard = []
        if pr["ver_flag"]:
            hard.append("orientation verifier FLAG (contract violation)")
        if rr["field_check"] < cfg.QC_FIELD_MIN:
            hard.append(f"field self-check {rr['field_check']:.3f} "
                        f"< {cfg.QC_FIELD_MIN}")
        if pl <= 0:
            hard.append("chosen z slices no atlas tissue")
        if rr["growth"] > cfg.QC_GROWTH_MAX:
            hard.append(f"registration inflated the section x{rr['growth']:.2f} "
                        f"> {cfg.QC_GROWTH_MAX}")

        flagged = bool(hard or (anomalies and weak))
        rows.append(dict(
            frame=i, verdict="review" if flagged else "pass",
            reasons=hard + (anomalies + weak if anomalies and weak else []),
            hard=hard, anomalies=anomalies, weak=weak,
            area_mm2=round(area, 3), plane_mm2=round(pl, 3),
            area_ratio=round(ratio, 3), dp_gap_mm=round(dp_gap, 3),
            theta_deg=pr["theta_deg"], theta_at_edge=edge,
            theta_resolved=pr["theta_resolved"],
            theta_contrast=pr["theta_contrast"],
            ver_outside_margin=round(verout, 4), ver_flag=pr["ver_flag"],
            field_check=rr["field_check"], growth=rr["growth"],
            fixed_mask_px=rr["fixed_mask_px"], mi=round(pr["mi"], 4),
            ncc=rr["ncc"]))

    review = [r["frame"] for r in rows if r["verdict"] == "review"]

    # ---- validation bolt-on: score the gate against the human, if recorded --
    errs = [rr.get("err_um") for rr in ref["sections"]]
    val = None
    if any(e is not None for e in errs):
        scored = [i for i in range(n) if errs[i] is not None]
        fail = {i for i in scored if errs[i] >= cfg.QC_FAIL_UM}
        fl = set(review) & set(scored)
        val = dict(fail_def_um=cfg.QC_FAIL_UM, n_scored=len(scored),
                   true_failures=sorted(fail), caught=sorted(fl & fail),
                   missed=sorted(fail - fl), false_alarms=sorted(fl - fail))

    out = cfg.stage_dir(a.brain, "s04")
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(brain=a.brain, age=mf["age"],
                   thresholds=dict(dp_gap_mm=cfg.QC_DP_GAP_MM,
                                   area_ratio_min=cfg.QC_AREA_RATIO_MIN,
                                   field_min=cfg.QC_FIELD_MIN,
                                   growth_max=cfg.QC_GROWTH_MAX),
                   n_review=len(review), review=review,
                   validation=val, secs=round(time.time() - t0, 1))
    (out / "qc.json").write_text(json.dumps(
        dict(summary=summary, sections=rows), indent=1), encoding="utf-8")

    print(f"\n{'sec':>4} {'ratio':>6} {'dpgap':>6} {'theta':>6} {'verout':>7} "
          f"{'growth':>6} {'mi':>6} {'ncc':>6}  verdict")
    for r in rows:
        print(f"{num[r['frame']]:>4} {r['area_ratio']:6.2f} {r['dp_gap_mm']:6.1f} "
              f"{r['theta_deg']:+6.0f} {r['ver_outside_margin']:7.3f} "
              f"{r['growth']:6.2f} {r['mi']:6.3f} {r['ncc']:6.3f}  "
              f"{'REVIEW -- ' + '; '.join(r['reasons']) if r['reasons'] else 'pass'}")
    print(f"\n  review queue: {review or 'empty'}")
    if val:
        print(f"  validation (err >= {val['fail_def_um']:.0f} um = failure, "
              f"{val['n_scored']} scored): caught {len(val['caught'])}/"
              f"{len(val['true_failures'])} failures "
              f"({val['caught']}), missed {val['missed'] or 'none'}, "
              f"false alarms {val['false_alarms'] or 'none'}")
    else:
        print("  no ground truth recorded in s03 -- validation skipped")

    qc(rows, summary, mf, out)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def qc(rows, summary, mf, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    col = {"pass": "#2e7d32", "review": "#c62828"}
    cols = [col[r["verdict"]] for r in rows]
    lines = [f"{'sec':>4} {'ratio':>6} {'dpgap':>6} {'theta':>6} {'verout':>7} "
             f"{'growth':>6} {'mi':>6} {'ncc':>6}  verdict"]
    for r in rows:
        lines.append(
            f"{num[r['frame']]:>4} {r['area_ratio']:6.2f} {r['dp_gap_mm']:6.1f} "
            f"{r['theta_deg']:+6.0f} {r['ver_outside_margin']:7.3f} "
            f"{r['growth']:6.2f} {r['mi']:6.3f} {r['ncc']:6.3f}  {r['verdict']}")
    lines.append("")
    for r in rows:
        if r["reasons"]:
            lines.append(f"section {num[r['frame']]} -> review:")
            lines += [f"    {reason}" for reason in r["reasons"]]
    val = summary["validation"]
    if val:
        lines.append(f"validation (err >= {val['fail_def_um']:.0f} um = "
                     f"failure): caught {len(val['caught'])}/"
                     f"{len(val['true_failures'])} "
                     f"{val['caught']}, missed {val['missed'] or 'none'}, "
                     f"false alarms {val['false_alarms'] or 'none'}")
    else:
        lines.append("no ground truth recorded -- validation skipped")
    # the verdict panel holds ~0.44 of the figure height; grow the figure so
    # every line of it stays on the page (0.16 in per line at this font)
    fig_h = max(8.6, 0.16 * (len(lines) + 2) / 0.44)
    fig = plt.figure(figsize=(15, fig_h))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15],
                          height_ratios=[0.8, 1.25], hspace=0.36, wspace=0.14,
                          left=0.07, right=0.98, top=0.845, bottom=0.05)

    # ---- B: area ratio ------------------------------------------------------
    ax = fig.add_subplot(gs[:, 0])
    ys = np.arange(n)
    ax.barh(ys, [r["area_ratio"] for r in rows], 0.62, color=cols)
    ax.axvline(cfg.QC_AREA_RATIO_MIN, color="#455a64", lw=1.2, ls="--")
    for r in rows:
        ax.text(r["area_ratio"] + 0.015, r["frame"], f"{r['area_ratio']:.2f}",
                va="center", fontsize=8.5)
    ax.set_yticks(ys, [f"section {num[i]}" for i in range(n)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("section tissue area / chosen atlas-plane area")
    ax.set_title("B -- weak self-evidence: tissue vs chosen plane\n"
                 f"dashed = {cfg.QC_AREA_RATIO_MIN:.2f}; B alone never flags",
                 fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.25, lw=0.5)

    # ---- A: consistency anomalies ------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(n)
    ax.bar(xs, [r["dp_gap_mm"] for r in rows], 0.62, color=cols)
    ax.axhline(cfg.QC_DP_GAP_MM, color="#455a64", lw=1.2, ls="--")
    top = max([r["dp_gap_mm"] for r in rows] + [cfg.QC_DP_GAP_MM]) * 1.75
    for r in rows:
        marks = (["theta@edge"] if r["theta_at_edge"] else []) + \
                (["verifier-out"] if r["ver_outside_margin"] > 0 else [])
        if marks:   # upright, so neighbouring frames' marks cannot overlap
            ax.text(r["frame"], r["dp_gap_mm"] + top * 0.02, " / ".join(marks),
                    ha="center", va="bottom", fontsize=7.5, color="#455a64",
                    rotation=90)
    ax.set_ylim(0, top)
    ax.set_xticks(xs, [num[i] for i in xs])
    ax.set_xlabel("section")
    ax.set_ylabel("|z used - z unconstrained| (mm)")
    ax.set_title("A -- consistency anomalies: DP z-override "
                 f"(dashed = {cfg.QC_DP_GAP_MM:.1f} mm)\ntext = theta at "
                 "window edge / verifier prefers out-of-window",
                 fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    # ---- verdicts -----------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), transform=ax.transAxes, va="top",
            family="monospace", fontsize=8.4, linespacing=1.35)

    fig.suptitle(
        f"s04 QC gate -- {summary['brain']} ({mf['age']})  |  flag = verifier "
        "flag  or  field self-check < "
        f"{cfg.QC_FIELD_MIN}  or  registration growth > {cfg.QC_GROWTH_MAX}"
        f"  or  (consistency anomaly AND tissue < "
        f"{cfg.QC_AREA_RATIO_MIN:.0%} of chosen plane)\n"
        "MI and NCC are recorded but gate nothing (measured non-separating: a "
        "healthy section scores below the true failures on both).  The gate "
        "never sees ground truth; the validation line does.",
        fontsize=10.5, x=0.07, ha="left")
    fig.savefig(out / "QC_s04_gate.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    main()
