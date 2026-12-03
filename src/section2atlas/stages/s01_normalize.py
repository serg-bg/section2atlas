"""Stage 1 -- ingest one animal folder and normalize its sections.

Reads the folder docs/DATA_FOLDER.md describes -- one two-channel TIFF per
section plus sections.csv -- in cutting order.  Per section: the DAPI channel
block-averaged to about 20 um/px, a tissue mask, the centroid and the physical
size.  The physical scale comes from the TIFF's own pixel size, so size is
never searched downstream, only verified.  A section the CSV marks mirrored is
flipped left-right on read (cio.read_dapi_signal), and s05 reads the native
pixels through the same call, so every stage sees one orientation and the
same two channels.

Which channel of the TIFF is DAPI and which the signal comes from the CSV's
dapi_channel and signal_channel (1 and the other one when blank); nothing
here verifies it, and the manifest says that.

The signal channel is read too, for one report-only check: which side of the
image the signal is on after the flip (signal_side; the expected side and
the thresholds are in config).  A signal on the unexpected side can mean a
wrong `mirrored` entry or a section mounted upside down; the manifest and
section_qc.csv say so, and nothing is flipped.

The CSV's z_mm is the Z ABBA shows on screen.  ABBA measures its own
slicingAxisPosition from a box 15 % larger than the atlas, so the manifest's
z_mm is the CSV value plus that margin (abba_reslice.abba_z_margin_mm, 1.0575 mm
for DeMBA at 25 um) and z_screen_mm keeps the value as typed.  Every later
stage takes z_mm as ABBA's slicingAxisPosition.

Usage:
  section2atlas stage s01 <animal folder>
"""
import argparse
import json
import pathlib
import time

import numpy as np
from scipy import ndimage as ndi

from section2atlas import abba_reslice as ar
from section2atlas import atlas
from section2atlas import config as cfg
from section2atlas import folder as fo
from section2atlas.core import geometry as geo
from section2atlas.core import io as cio
from section2atlas.core import scoring as sc


def pad_to(arrs, shape):
    """Each array top-left anchored in a zero canvas of `shape`, so working
    pixel (y, x) still maps to native (y*block, x*block)."""
    out = np.zeros((len(arrs), *shape), arrs[0].dtype)
    for k, a in enumerate(arrs):
        out[k, :a.shape[0], :a.shape[1]] = a
    return out


def signal_side(signal, mask):
    """Share of the signal on the expected side of the image
    (cfg.SIGNAL_IMAGE_SIDE), by two measures over the tissue: the signal
    above its median, and the brightest cfg.SIDE_TOP_FRAC of the pixels.
    The midline is the tissue's bounding-box centre.  Verdict ok /
    unexpected only when both measures agree (thresholds in config), else
    undecided."""
    m = ndi.binary_dilation(mask, iterations=8)   # signal runs past the DAPI edge
    xs = np.flatnonzero(m.any(axis=0))
    cx = int(round((xs[0] + xs[-1] + 1) / 2))
    expected = np.zeros(m.shape, bool)
    if cfg.SIGNAL_IMAGE_SIDE == "right":
        expected[:, cx:] = True
    else:
        expected[:, :cx] = True
    v = signal[m]
    sig = np.clip(signal - np.median(v), 0, None) * m
    share = float(sig[expected].sum() / sig.sum()) if sig.sum() > 0 else None
    top = (signal >= np.quantile(v, 1 - cfg.SIDE_TOP_FRAC)) & m
    top_share = float((top & expected).sum() / top.sum()) if top.any() else None
    if share is None or top_share is None:
        verdict = "undecided"
    elif min(share, top_share) >= 0.5 and max(share, top_share) >= cfg.SIDE_OK:
        verdict = "ok"
    elif max(share, top_share) <= 0.5 and min(share, top_share) <= cfg.SIDE_BAD:
        verdict = "unexpected"
    else:
        verdict = "undecided"
    return dict(signal_side=verdict,
                signal_side_share=None if share is None else round(share, 4),
                signal_side_top=None if top_share is None else round(top_share, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path,
                    help="animal folder laid out as docs/DATA_FOLDER.md asks")
    a = ap.parse_args()
    t0 = time.time()

    data = fo.load(a.folder)
    brain, secs = data["brain"], data["sections"]
    n = len(secs)
    # block factor: the LARGEST integer keeping the working pitch at or below
    # the 20 um design target.  round() overshot on P7 (0.9739 um x 21 =
    # 20.45 um) -- coarser than the canvas and incommensurate with the
    # references' 4x pyramid grid, which s03's pitch gate then refuses.
    f = max(1, int(cfg.WORK_UM // data["px_um"]))
    work_um = data["px_um"] * f
    n_z = sum(s["z_mm"] is not None for s in secs)
    z_pad = ar.abba_z_margin_mm(atlas.SHAPE)
    tilt = (f"tilt ({data['rotX_deg']:+g}, {data['rotY_deg']:+g}) deg"
            if data["rotX_deg"] is not None else "no tilt")
    print(f"{brain} ({data['age']}): {n} sections, {data['px_um']:.4f} um/px "
          f"-> working res {work_um:.2f} um (block {f}); DAPI = channel "
          f"{data['dapi_channel']}, signal = channel {data['signal_channel']}; "
          f"the CSV gives z on "
          f"{n_z}/{n} rows and {tilt}"
          + (f"; z_mm = CSV value + {z_pad:.4f} mm (ABBA's on-screen Z -> its "
             f"slicing-axis position)" if n_z else ""), flush=True)

    imgs, masks, rows = [], [], []
    for i, s in enumerate(secs):
        tt = time.time()
        dapi, signal = cio.read_dapi_signal(s["path"], data, s["mirrored"])
        img = cio.block_mean(dapi, f)
        m = sc.ingest_mask(img)
        st = geo.mask_stats(m, work_um)
        side = signal_side(cio.block_mean(signal, f), m)
        imgs.append(img)
        masks.append(m)
        z_screen = s["z_mm"]
        rows.append(dict(frame=i, order=s["order"], file=s["file"],
                         label=pathlib.Path(s["file"]).stem,
                         z_mm=None if z_screen is None else round(z_screen + z_pad, 4),
                         z_screen_mm=z_screen,
                         mirrored=bool(s["mirrored"]), notes=s["notes"],
                         shape_yx=s["shape_yx"], work_shape=list(img.shape),
                         centroid_px=st["centroid_px"],
                         area_mm2=round(st["area_mm2"], 3),
                         equiv_diam_mm=round(st["equiv_diam_mm"], 3),
                         mask_frac=round(st["mask_frac"], 4), **side))
        print(f"  {i:2d} {s['file']}: mask {st['mask_frac']*100:5.1f}%  "
              f"area {st['area_mm2']:6.2f} mm2  "
              f"d_eq {st['equiv_diam_mm']:5.2f} mm"
              + ("  flipped (mirrored)" if s["mirrored"] else "")
              + f"  signal {_pct(side['signal_side_share'])} "
              f"{cfg.SIGNAL_IMAGE_SIDE} ({side['signal_side']})"
              + f"  ({time.time()-tt:.0f} s)", flush=True)

    n_unexp = sum(r["signal_side"] == "unexpected" for r in rows)
    n_und = sum(r["signal_side"] == "undecided" for r in rows)
    print(f"  signal side: {n - n_unexp - n_und} ok, {n_unexp} unexpected, "
          f"{n_und} undecided (expected on the {cfg.SIGNAL_IMAGE_SIDE} of the "
          f"image after the flip: labeling side {cfg.LABELING_SIDE})", flush=True)
    if n_unexp > n / 2:
        print(f"  !! MAJORITY of sections ({n_unexp}/{n}) have the signal on "
              f"the unexpected side -- is the labeling really "
              f"{cfg.LABELING_SIDE} for this brain, or is the CSV's mirrored "
              f"column inverted?  Check before trusting the flags", flush=True)

    # frames may differ in size between sections; downstream stacks them, so
    # pad to the largest (zeros = background, top-left anchored)
    shape = (max(im.shape[0] for im in imgs), max(im.shape[1] for im in imgs))
    out = cfg.stage_dir(brain, "s01")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "sections.npz", imgs=pad_to(imgs, shape),
                        masks=pad_to(masks, shape))
    manifest = dict(
        brain=brain, age=data["age"], source=data["folder"],
        n_sections=n, n_channels=data["n_channels"],
        dapi_channel=data["dapi_channel"],
        signal_channel=data["signal_channel"],
        channel_note=("dapi_channel and signal_channel number the TIFF's "
                      "channels from 1, as sections.csv does (blank there: "
                      "DAPI 1, signal the other channel); not verified"),
        px_um=data["px_um"], work_um=work_um, block=f, work_shape=list(shape),
        rotX_deg=data["rotX_deg"], rotY_deg=data["rotY_deg"],
        abba_z_margin_mm=round(z_pad, 6),
        z_note=("z_mm = the CSV's z_mm + abba_z_margin_mm: the CSV holds the Z "
                "ABBA shows on screen, z_mm is ABBA's slicingAxisPosition (the "
                "value in its state file and exports); z_screen_mm is the CSV "
                "value as typed"),
        plane_given=fo.plane_given(data),
        signal_side_note=(f"signal expected on the {cfg.SIGNAL_IMAGE_SIDE} of "
                          f"the image after the flip (labeling side "
                          f"{cfg.LABELING_SIDE}); signal_side_share = share of "
                          f"the signal above the tissue median on that side, "
                          f"signal_side_top = share of the brightest "
                          f"{cfg.SIDE_TOP_FRAC:.1%} of tissue pixels; "
                          f"report-only, nothing is flipped"),
        n_signal_side_unexpected=n_unexp, n_signal_side_undecided=n_und,
        sections=rows, secs=round(time.time() - t0, 1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                       encoding="utf-8")

    qc(imgs, masks, rows, manifest, out)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def _pct(v):
    return "n/a" if v is None else f"{v:.0%}"


def qc(imgs, masks, rows, mf, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(imgs)
    nc = 4
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.3 * nr + 0.9),
                             gridspec_kw=dict(hspace=0.42))
    for ax in np.ravel(axes):
        ax.axis("off")
    for i, (img, m, r) in enumerate(zip(imgs, masks, rows)):
        ax = np.ravel(axes)[i]
        v = img[img > 0]
        ax.imshow(img, cmap="gray", vmin=0,
                  vmax=np.percentile(v, 99.5) if v.size else 1)
        ax.contour(m, levels=[0.5], colors="#00e5ff", linewidths=0.8)
        cx, cy = r["centroid_px"]
        ax.plot(cx, cy, "+", color="#ffee58", ms=12, mew=1.6)
        z = (f"ABBA Z {r['z_screen_mm']:.3f} mm" if r["z_screen_mm"] is not None
             else "no z")
        ax.set_title(f"{r['order']}: {r['label'][:30]}\n{z}, "
                     f"{r['area_mm2']:.1f} mm2"
                     + (", flipped" if r["mirrored"] else "")
                     + f"\nsignal {_pct(r['signal_side_share'])} "
                     f"{cfg.SIGNAL_IMAGE_SIDE}: {r['signal_side']}",
                     fontsize=8.5,
                     color="#c62828" if r["signal_side"] == "unexpected"
                     else "black")
    fig.suptitle(
        f"s01 ingest -- {mf['brain']} ({mf['age']})  |  {mf['n_sections']} "
        f"sections in CSV order, channel {mf['dapi_channel']} (DAPI), "
        f"{mf['work_um']:.1f} um/px working res\n"
        f"cyan = tissue mask, + = centroid; mirrored sections are shown "
        f"flipped, as every stage sees them; signal expected on the "
        f"{cfg.SIGNAL_IMAGE_SIDE} (red title = unexpected side)",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "QC_s01_ingest.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
