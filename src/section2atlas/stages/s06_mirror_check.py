"""Stage 6 -- per-section mirror (flip) check.  Flag-only, never fixes.

A mirror-mounted section that was never flipped back registers beautifully
(coronal anatomy is near-symmetric) but with L and R swapped -- invisible to
every anatomy-based check, measured end to end on P14_brain1.  The one
thing in the data that knows the true orientation is one-sided signal:
within a brain the signal must land in the same hemisphere on every section.

Reads ONLY s05's readout + the s01 manifest -- no registration code is
touched and no upstream output changes.  The signal channel is picked blind:
the non-DAPI channel with the strongest lateralization (a channel hovering
near 50 % everywhere carries no side evidence).  Verdicts per section, vs
config.LABELING_SIDE:

  ok              signal L-share >= cfg.MIRROR_L_OK
  mirror_suspect  L-share <= cfg.MIRROR_L_BAD  -> human review
  undecided       in between (weak/ambiguous signal), or no channel in the
                  brain is lateralized enough -- reported, never guessed

Usage:
  section2atlas stage s06 <brain>
"""
import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np                                                 # noqa: E402

from section2atlas import config as cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    a = ap.parse_args()
    num = {s["frame"]: s["order"] for s in json.loads(
        (cfg.stage_dir(a.brain, "s01") / "manifest.json")
        .read_text(encoding="utf-8"))["sections"]}

    qc_review = set(json.loads((cfg.stage_dir(a.brain, "s04") / "qc.json")
                               .read_text(encoding="utf-8"))["summary"]["review"])

    sig = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    with open(cfg.stage_dir(a.brain, "s05") / "readout.csv", encoding="utf-8",
              newline="") as f:
        rdr = csv.DictReader(f)
        chans = [c[:-4] for c in rdr.fieldnames if c.endswith("_sig")]
        for r in rdr:
            for c in chans:
                sig[c][int(r["frame"])][r["hemi"]] += float(r[f"{c}_sig"])

    frames = sorted(sig[chans[0]])
    cands = [c for c in chans if c != "dapi"]
    if not cands:
        raise SystemExit(f"FATAL: only the DAPI channel exists -- no signal "
                         f"channel to check mirroring with")

    def lshare(c, fr):
        L, R = sig[c][fr].get("L", 0.0), sig[c][fr].get("R", 0.0)
        return L / (L + R) if L + R > 0 else float("nan")

    lat = {c: float(np.nanmean([abs(lshare(c, fr) - 0.5) for fr in frames]))
           for c in cands}
    ch = max(lat, key=lat.get)
    print(f"{a.brain}: signal-channel candidates (mean |L-share - 0.5|): "
          f"{ {c: round(v, 3) for c, v in lat.items()} } -> channel {ch}",
          flush=True)

    decidable = lat[ch] >= cfg.MIRROR_MIN_LAT
    if not decidable:
        print(f"  !! no channel is lateralized enough "
              f"(best {lat[ch]:.3f} < {cfg.MIRROR_MIN_LAT}) -- every section "
              f"is UNDECIDED, mirror state unverifiable for this brain",
              flush=True)
    if cfg.LABELING_SIDE != "L":
        raise SystemExit("FATAL: s06 is written for LABELING_SIDE='L'; "
                         "review thresholds before changing the anchor")

    rows = []
    for fr in frames:
        s = lshare(ch, fr)
        if not decidable or np.isnan(s):
            v = "undecided"
        elif s >= cfg.MIRROR_L_OK:
            v = "ok"
        elif s <= cfg.MIRROR_L_BAD:
            v = "mirror_suspect"
        else:
            v = "undecided"
        rows.append(dict(frame=fr, l_share=None if np.isnan(s) else round(s, 4),
                         verdict=v, qc_review=fr in qc_review))

    # a suspect whose registration s04 already distrusts is a SYMPTOM (a
    # broken warp scrambles the signal side too), not a hidden flip -- the
    # actionable list is the CLEAN suspects: registration looked fine, sides
    # swapped anyway
    sus_clean = [r["frame"] for r in rows
                 if r["verdict"] == "mirror_suspect" and not r["qc_review"]]
    sus_inrev = [r["frame"] for r in rows
                 if r["verdict"] == "mirror_suspect" and r["qc_review"]]
    n_bad = len(sus_clean) + len(sus_inrev)
    n_und = sum(r["verdict"] == "undecided" for r in rows)
    if decidable and n_bad > len(rows) / 2:
        print(f"  !! MAJORITY of sections ({n_bad}/{len(rows)}) flag as "
              f"mirrored -- is the labeling really "
              f"{cfg.LABELING_SIDE} for this brain?  Verify the anchor "
              f"before trusting these flags", flush=True)

    out = cfg.stage_dir(a.brain, "s06")
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(brain=a.brain, signal_channel=ch, dapi_channel="dapi",
                   channel_lateralization={str(c): round(v, 4)
                                           for c, v in lat.items()},
                   decidable=decidable, anchor=cfg.LABELING_SIDE,
                   thresholds=dict(ok=cfg.MIRROR_L_OK, bad=cfg.MIRROR_L_BAD,
                                   min_lat=cfg.MIRROR_MIN_LAT),
                   n_ok=len(rows) - n_bad - n_und, n_mirror_suspect=n_bad,
                   n_undecided=n_und,
                   mirror_suspects_clean=sus_clean,
                   mirror_suspects_already_in_qc_review=sus_inrev)
    (out / "mirror_check.json").write_text(json.dumps(
        dict(summary=summary, sections=rows), indent=1), encoding="utf-8")
    print(f"  verdicts: {summary['n_ok']} ok, {n_bad} mirror-suspect "
          f"(hidden flips in sections {[num[i] for i in sus_clean]}; "
          f"already-under-QC-review {[num[i] for i in sus_inrev]}), "
          f"{n_und} undecided", flush=True)

    qc(a.brain, rows, summary, out, num)
    print(f"wrote {out}/", flush=True)


def qc(brain, rows, summary, out, num):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"ok": "#1a7a1a", "mirror_suspect": "#d32f2f",
           "undecided": "#9e9e9e"}
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.axhspan(cfg.MIRROR_L_OK, 1.0, color="#1a7a1a", alpha=0.07)
    ax.axhspan(0.0, cfg.MIRROR_L_BAD, color="#d32f2f", alpha=0.07)
    for r in rows:
        if r["l_share"] is None:
            continue
        if r["verdict"] == "mirror_suspect" and r["qc_review"]:
            ax.plot(r["frame"], r["l_share"], "o", ms=7, mfc="none",
                    mec=col["mirror_suspect"], mew=1.6, zorder=3)
        else:
            ax.plot(r["frame"], r["l_share"], "o", ms=7,
                    color=col[r["verdict"]], zorder=3)
    ax.axhline(0.5, color="#888", lw=0.8, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xticks([r["frame"] for r in rows], [num[r["frame"]] for r in rows])
    ax.set_xlabel("section", fontsize=10)
    ax.set_ylabel(f"ch{summary['signal_channel']} signal share in LEFT "
                  f"hemisphere", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for v, lab in (("ok", "ok"), ("mirror_suspect", "mirror suspect"),
                   ("undecided", "undecided")):
        ax.plot([], [], "o", ms=7, color=col[v], label=lab)
    ax.plot([], [], "o", ms=7, mfc="none", mec=col["mirror_suspect"],
            mew=1.6, label="suspect, already in QC review")
    ax.legend(fontsize=9, frameon=False, loc="center right")
    ax.set_title(
        f"s06 mirror check — {brain}:  {summary['n_ok']} ok, "
        f"{summary['n_mirror_suspect']} mirror-suspect, "
        f"{summary['n_undecided']} undecided"
        + ("" if summary["decidable"] else "   (NO lateralized channel — "
           "unverifiable)"),
        fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out / "QC_s06_mirror.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
