"""Stage 5 -- per-region fluorescence readout in NATIVE section space.

THE MEASUREMENT IS NEVER RESAMPLED.  Atlas labels are transported to every
full-resolution section pixel and the raw pixel values are summed per region
per channel.  No section intensity is ever interpolated, warped or rescaled.

Label transport, per native pixel (every step exact or self-checked):

  native px --(block-mean geometry, exact)--> working px
            --(inverse of the render similarity, analytic; verified by a
               runtime round-trip test)--> moving-canvas px
            --(elastix field, numerically INVERTED by fixed-point iteration;
               per-section residual recorded)--> fixed-canvas px
            --(nearest neighbour)--> label

The fixed-canvas label plane is the annotation volume sliced by the SAME
frozen ABBA convention as s02/s03 (abba_reslice mode='abba', double nearest
neighbour -- labels are never blended) at the section's chosen z, centred by
the plane shift recorded in refine.json.  Nothing is re-derived that could
drift from what elastix actually saw.

The elastix field d maps fixed -> moving (s03 convention, self-checked there);
readout needs moving -> fixed, so d is inverted by iterating v = w - d(v).
The composition residual |(v + d(v)) - w| over the moving tissue mask is
recorded per section and warned about loudly if p95 > 0.5 canvas px (10 um).

Sections flagged by the s04 gate are still measured but carry qc='review' in
every output row -- exclude them downstream, do not trust their numbers.

HEMISPHERE: every row is split L/R at the atlas midline -- the ML axis of the
'asr' volume (index 0 = RIGHT), a straight line in atlas space obtained from
the same slicing matrix that rendered the planes, transported through the
warp chain like any label.  Direction is asserted at runtime and was
empirically confirmed on test brains whose signal side was known.

LABELED-PIXEL METRICS: the question is "where does the signal land", and a
raw mean cannot answer it -- the autofluorescence baseline dominates.  Per
channel, per section, background = tissue median; bright threshold =
median + cfg.READOUT_BRIGHT_K * MAD.  Each (region, hemi) row
reports bright_n / bright_frac (pixels above threshold) and sig (integrated
value above the median) alongside the raw sum/mean.  MAD = 0 aborts loudly.

LABEL IMAGES: labels/<section file> is the region at every native pixel as a
16-bit TIFF in the section file's own size and orientation (flipped back if
the CSV said mirrored), so it overlays the file pixel for pixel in Fiji or
QuPath.  Pixel values index the Allen structure graph (cfg.STRUCTURES, 1327
regions, fetched 2026-08-11): 0 = outside the tissue mask or the atlas, then
the graph's ids in ascending order, so a value means the same region in every
brain and every run.  labels/legend.csv lists the whole index and readout.csv
carries each row's value as label_value.  The ids themselves cannot be the
pixel values: Allen ids reach 6e8, beyond 16 bits and beyond what Fiji's
float32 view of a 32-bit TIFF represents exactly.  Every id in the three
DeMBA annotation volumes is in the graph (checked 2026-11-06); an id outside
it has no pixel value and aborts the stage loudly.

CONTRALATERAL DIFFERENCE: per channel, each (region, hemi) row also carries
its mean and bright_frac minus the same region's other hemisphere in the same
section (`_minus_contra`).  When the signal is one-sided (cfg.LABELING_SIDE),
the other side is the same tissue, slide and exposure without signal: the
background a region's own pixels cannot give where the signal is diffuse
(diffuse signal lifts a whole region by a few counts with few bright pixels).
Blank when the other side is absent or either side has fewer than
cfg.READOUT_MIN_PX pixels (a sliver at an atlas boundary).

Usage:
  section2atlas stage s05 <brain>
"""
import argparse
import csv
import json
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np                                                 # noqa: E402
from scipy import ndimage as ndi                                   # noqa: E402

from section2atlas import config as cfg  # noqa: E402
from section2atlas.core import canvas as cv  # noqa: E402
from section2atlas.core import io as cio  # noqa: E402

from section2atlas import abba_reslice as ar  # noqa: E402

H, W = cfg.CANVAS_HW
STRIP = 1024                      # native rows per processing strip


def frame_to_canvas_pts(fx, fy, centre_xy, work_um, theta_deg, t_px):
    """Exact inverse of cv.canvas_to_frame_pts (the render similarity)."""
    s = cfg.CANVAS_UM / work_um
    th = np.deg2rad(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    ux = (np.asarray(fx, np.float64) - centre_xy[0]) / s
    uy = (np.asarray(fy, np.float64) - centre_xy[1]) / s
    return (ct * ux - st * uy + t_px[0] + cv.CX0,
            st * ux + ct * uy + t_px[1] + cv.CY0)


def _selftest_inverse():
    """The analytic inverse must round-trip the real forward map to float
    precision -- a convention derived at runtime cannot silently be wrong."""
    rng = np.random.default_rng(1)
    vx, vy = rng.uniform(0, W, 50), rng.uniform(0, H, 50)
    args = ((123.4, 210.7), 19.55, 37.0, (12.0, -7.0))
    fx, fy = cv.canvas_to_frame_pts(vx, vy, *args)
    bx, by = frame_to_canvas_pts(fx, fy, *args)
    err = np.hypot(bx - vx, by - vy).max()
    assert err < 1e-9, f"similarity inverse broken: max round-trip {err}"


def invert_field(d, iters=10):
    """Inverse displacement e on the moving canvas grid: (w + e(w)) + d(...)
    returns to w.  Fixed-point iteration v <- w - d(v), bilinear field lookup,
    edge-extended so slight overshoot stays finite."""
    wx, wy = cv.CC.copy(), cv.RR.copy()
    vx, vy = wx.copy(), wy.copy()
    for _ in range(iters):
        dx = ndi.map_coordinates(d[..., 0], [vy, vx], order=1, mode="nearest")
        dy = ndi.map_coordinates(d[..., 1], [vy, vx], order=1, mode="nearest")
        vx, vy = wx - dx, wy - dy
    return np.stack([(vx - wx).reshape(H, W),
                     (vy - wy).reshape(H, W)], axis=-1).astype(np.float32)


def apply_field(e, px, py):
    """Points + bilinearly interpolated displacement."""
    ex = ndi.map_coordinates(e[..., 0], [py, px], order=1, mode="nearest")
    ey = ndi.map_coordinates(e[..., 1], [py, px], order=1, mode="nearest")
    return px + ex, py + ey


def hemi_coeffs(params, vshape, z_mm, plane_shift_dy_dx):
    """Atlas ML voxel coordinate of a CENTRED-canvas point as a linear form
    ml = a*vx + b*vy + c0.  'asr' volume: ML index 0 = RIGHT hemisphere, so
    ml >= centre (returned last) means LEFT.  Derived from the same slicing
    matrix that rendered the planes; direction asserted."""
    M = ar.slicing_matrix(params["rotationX_rad"], params["rotationY_rad"])
    w0, w1, w2 = ar.W_ORIGIN
    s08 = (cfg.CANVAS_UM / 1000.0) / ar.ATLAS_RES_MM
    sh_dy, sh_dx = plane_shift_dy_dx
    a = M[2, 0] * s08
    b = M[2, 1] * s08
    c_ml = vshape[2] / 2.0
    c0 = (c_ml + M[2, 0] * (w0 - s08 * sh_dx)
          + M[2, 1] * (w1 - s08 * sh_dy)
          + M[2, 2] * (z_mm / ar.ATLAS_RES_MM + w2))
    assert a > 0, "ML must increase with canvas x ('asr' convention broken)"
    return a, b, c0, c_ml


def label_index(struct):
    """Pixel values of the label images: 0, then every id of the structure
    graph in ascending order.  Fixed by the graph, not by the brain."""
    ids = np.array([0] + sorted(struct), np.int64)
    if ids.size > 65535:
        raise RuntimeError(f"{ids.size} regions: more than a 16-bit label "
                           "image can index")
    return ids


def write_labels(path, lab, px_um, mirrored):
    """The label image in the section file's own orientation: flipped back
    when the CSV said mirrored.  ImageJ TIFF with the pixel size, zlib."""
    import tifffile
    tifffile.imwrite(path, np.ascontiguousarray(lab[:, ::-1] if mirrored else lab),
                     imagej=True, resolution=(1 / px_um, 1 / px_um),
                     metadata={"unit": "micron"}, compression="zlib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    a = ap.parse_args()
    t0 = time.time()
    _selftest_inverse()

    s01 = cfg.stage_dir(a.brain, "s01")
    s03 = cfg.stage_dir(a.brain, "s03")
    mf = json.loads((s01 / "manifest.json").read_text(encoding="utf-8"))
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    ref = json.loads((s03 / "refine.json").read_text(encoding="utf-8"))
    qcj = cfg.stage_dir(a.brain, "s04") / "qc.json"
    if not qcj.exists():
        raise FileNotFoundError(f"{qcj} -- run s04 first; the readout refuses "
                                "to emit rows without QC verdicts")
    verdict = {r["frame"]: r["verdict"]
               for r in json.loads(qcj.read_text(encoding="utf-8"))["sections"]}
    struct = {int(k): v for k, v in json.loads(
        cfg.STRUCTURES.read_text(encoding="utf-8"))["structures"].items()}
    ids_all = label_index(struct)
    n, n_ch = len(ref["sections"]), mf["n_channels"]
    # the channels arrive as cfg.CHANNEL_NAMES orders them, whatever their
    # order in the file (cio.read_dapi_signal)
    dapi = cfg.CHANNEL_NAMES.index("dapi")
    meas_ch = [c for c in range(n_ch) if c != dapi]
    px_um, block = mf["px_um"], mf["block"]
    work_um = mf["work_um"]
    with np.load(s01 / "sections.npz") as z:
        masks_w = z["masks"]
    with np.load(s03 / "fields.npz") as z:
        fields = z["fields"]

    print(f"{a.brain}: slicing annotation planes at the chosen z "
          f"(same frozen ABBA convention as s02/s03)", flush=True)
    params = cio.load_tilt(a.brain)
    ann = cio.load_atlas(mf["age"], kind="annotation")
    vshape = ann.shape
    labels_fx = []
    for r in ref["sections"]:
        L = ar.slice_atlas(ann, params["rotationX_rad"],
                           params["rotationY_rad"], r["z_mm"],
                           out_shape=(H, W), out_px_um=cfg.CANVAS_UM)
        labels_fx.append(cv.shift_img(L.astype(np.int64),
                                      *r["plane_shift_dy_dx"]))
    del ann
    # every id the planes carry must have a pixel value in the label images
    unknown = np.setdiff1d(
        np.unique(np.concatenate([np.unique(L) for L in labels_fx])), ids_all)
    if unknown.size:
        raise RuntimeError(f"{unknown.size} annotation ids are not in the "
                           f"Allen structure graph and have no label value: "
                           f"{unknown.tolist()[:20]}")
    out = cfg.stage_dir(a.brain, "s05")
    labels_dir = out / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    mm2_px = (px_um / 1000.0) ** 2
    rows_out, frames_out, warns = [], [], []
    HEMI = ("R", "L")                 # side index 0/1; 'asr': ML index 0 = R
    for r in ref["sections"]:
        i = r["frame"]
        ts = time.time()
        e = invert_field(fields[i])

        # inversion self-check over the moving tissue mask
        mv_mask = cv.shift_img(
            cv.render(masks_w[i], r["centre_px"], work_um, r["theta_deg"],
                      is_mask=True), r["t_canvas_px"][1], r["t_canvas_px"][0])
        my, mx = np.nonzero(mv_mask)
        vx, vy = apply_field(e, mx.astype(np.float64), my.astype(np.float64))
        fx2 = ndi.map_coordinates(fields[i][..., 0], [vy, vx], order=1,
                                  mode="nearest")
        fy2 = ndi.map_coordinates(fields[i][..., 1], [vy, vx], order=1,
                                  mode="nearest")
        resid = np.hypot(vx + fx2 - mx, vy + fy2 - my)
        res_med = float(np.median(resid)) if resid.size else 0.0
        res_p95 = float(np.percentile(resid, 95)) if resid.size else 0.0
        if res_p95 > 0.5:
            warns.append(f"section {num[i]}: field inversion residual p95 "
                         f"{res_p95:.2f} canvas px (> 0.5 = 10 um)")

        L = labels_fx[i]
        ids = np.unique(L)                       # includes 0 = background
        K = ids.size
        # the section's own TIFF, flipped if the CSV says mirrored: the same
        # read s01 made, so working and native pixels line up
        sec = mf["sections"][i]
        path = pathlib.Path(mf["source"]) / sec["file"]
        chans = cio.read_dapi_signal(path, mf, sec["mirrored"])
        h, w = chans[0].shape
        lab_img = np.zeros((h, w), np.uint16)    # region index per native px
        mask_nat = np.zeros((h, w), bool)        # native tissue mask (NN up)
        rep = np.repeat(np.repeat(masks_w[i], block, 0), block, 1)[:h, :w]
        mask_nat[:rep.shape[0], :rep.shape[1]] = rep   # s01 pads small frames

        # per-channel background over this section's tissue pixels
        med, mad, thr = [], [], []
        for c in range(n_ch):
            hist = np.bincount(chans[c][mask_nat].ravel(), minlength=65536)
            cum = np.cumsum(hist)
            m_ = int(np.searchsorted(cum, 0.5 * cum[-1]))
            dev = np.zeros(65536, np.int64)
            nz = np.nonzero(hist)[0]
            np.add.at(dev, np.abs(nz - m_), hist[nz])
            d_ = int(np.searchsorted(np.cumsum(dev), 0.5 * cum[-1]))
            if d_ == 0:
                raise RuntimeError(
                    f"section {num[i]} ch{c}: MAD = 0 -- intensity distribution "
                    "degenerate, cannot set a bright threshold")
            med.append(float(m_))
            mad.append(float(d_))
            thr.append(float(m_) + cfg.READOUT_BRIGHT_K * float(d_))

        a_, b_, c0_, cml_ = hemi_coeffs(params, vshape, r["z_mm"],
                                        r["plane_shift_dy_dx"])
        cnt = np.zeros((2, K), np.int64)
        sums = np.zeros((n_ch, 2, K), np.float64)
        sig = np.zeros((n_ch, 2, K), np.float64)
        bright = np.zeros((n_ch, 2, K), np.int64)
        n_tis = n_unlab = n_out = 0

        for y0 in range(0, h, STRIP):
            y1 = min(y0 + STRIP, h)
            m = mask_nat[y0:y1]
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            fxw = (xs + 0.5) / block - 0.5       # native -> working px centres
            fyw = (ys + y0 + 0.5) / block - 0.5
            wx_c, wy_c = frame_to_canvas_pts(fxw, fyw, r["centre_px"], work_um,
                                             r["theta_deg"], r["t_canvas_px"])
            vx_c, vy_c = apply_field(e, wx_c, wy_c)
            ix = np.rint(vx_c).astype(np.int64)
            iy = np.rint(vy_c).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            lab = np.zeros(ys.size, np.int64)
            lab[ok] = L[iy[ok], ix[ok]]
            lab_img[y0:y1][m] = np.searchsorted(ids_all, lab)
            n_tis += ys.size
            n_out += int((~ok).sum())
            n_unlab += int((lab == 0).sum() - (~ok).sum())
            sel = lab > 0
            if not sel.any():
                continue
            idx = np.searchsorted(ids, lab[sel])
            side = (a_ * vx_c[sel] + b_ * vy_c[sel] + c0_ >= cml_).astype(int)
            vms = [ch[y0:y1][m][sel].astype(np.float64) for ch in chans]
            for hx in (0, 1):
                hs = side == hx
                if not hs.any():
                    continue
                idx_h = idx[hs]
                cnt[hx] += np.bincount(idx_h, minlength=K)
                for c in range(n_ch):
                    v = vms[c][hs]
                    sums[c, hx] += np.bincount(idx_h, weights=v, minlength=K)
                    sig[c, hx] += np.bincount(
                        idx_h, weights=np.maximum(v - med[c], 0.0),
                        minlength=K)
                    bright[c, hx] += np.bincount(idx_h[v > thr[c]],
                                                 minlength=K)

        write_labels(labels_dir / sec["file"], lab_img, px_um, sec["mirrored"])
        del lab_img

        order = np.argsort(cnt.sum(axis=0))[::-1]
        for k in order:
            if ids[k] == 0 or cnt[:, k].sum() == 0:
                continue
            s = struct[int(ids[k])]
            for hx in (0, 1):
                n = int(cnt[hx, k])
                if n == 0:
                    continue
                n_other = int(cnt[1 - hx, k])
                contra = min(n, n_other) >= cfg.READOUT_MIN_PX
                row = dict(frame=i, qc=verdict[i], region_id=int(ids[k]),
                           acronym=s["acronym"], name=s["name"], hemi=HEMI[hx],
                           label_value=int(np.searchsorted(ids_all, ids[k])),
                           n_px=n, area_mm2=round(n * mm2_px, 6))
                for c, nm in enumerate(cfg.CHANNEL_NAMES[:n_ch]):
                    mean = float(sums[c, hx, k]) / n
                    frac = float(bright[c, hx, k]) / n
                    row[f"{nm}_sum"] = round(float(sums[c, hx, k]), 1)
                    row[f"{nm}_mean"] = round(mean, 2)
                    row[f"{nm}_bright_n"] = int(bright[c, hx, k])
                    row[f"{nm}_bright_frac"] = round(frac, 5)
                    row[f"{nm}_sig"] = round(float(sig[c, hx, k]), 1)
                    row[f"{nm}_mean_minus_contra"] = round(
                        mean - float(sums[c, 1 - hx, k]) / n_other, 2) if contra else None
                    row[f"{nm}_bright_frac_minus_contra"] = round(
                        frac - float(bright[c, 1 - hx, k]) / n_other, 5) if contra else None
                rows_out.append(row)

        shares = {}
        for c in meas_ch:
            stot = sig[c].sum(axis=1)
            shares[c] = (round(float(stot[1] / stot.sum()), 4)
                         if stot.sum() > 0 else None)
        # one measured channel -> its share; several (3-channel stacks) ->
        # no single "measured" share, the per-channel dict carries them
        lshare = shares[meas_ch[0]] if len(meas_ch) == 1 else None
        nreg = int(sum(1 for k in range(K)
                       if ids[k] != 0 and cnt[:, k].sum() > 0))
        frames_out.append(dict(
            frame=i, qc=verdict[i], n_regions=nreg, tissue_px=int(n_tis),
            labeled_frac=round(1.0 - (n_unlab + n_out) / max(n_tis, 1), 4),
            outside_frac=round(n_out / max(n_tis, 1), 4),
            inv_resid_med_px=round(res_med, 4),
            inv_resid_p95_px=round(res_p95, 4),
            background=[dict(channel=c, median=med[c], mad=mad[c],
                             bright_threshold=round(thr[c], 1))
                        for c in range(n_ch)],
            sig_L_share_measured=lshare,
            sig_L_share_by_channel={str(c): v for c, v in shares.items()}))
        print(f"  section {num[i]:2d} [{verdict[i]:6s}] {nreg:3d} regions, "
              f"{frames_out[-1]['labeled_frac']:.1%} of tissue labeled, "
              f"signal L-share "
              + ", ".join(f"{cfg.CHANNEL_NAMES[c]} "
                          f"{'n/a' if v is None else format(v, '.0%')}"
                          for c, v in shares.items())
              + f", resid p95 {res_p95:.3f} px ({time.time()-ts:.0f} s)",
              flush=True)

    with open(labels_dir / "legend.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["value", "region_id", "acronym", "name"])
        wr.writerow([0, 0, "", "outside the tissue or the atlas"])
        for k, rid in enumerate(ids_all[1:], 1):
            s = struct[int(rid)]
            wr.writerow([k, int(rid), s["acronym"], s["name"]])

    cols = (["frame", "qc", "region_id", "acronym", "name", "hemi",
             "label_value", "n_px", "area_mm2"]
            + [f"{nm}_{k}" for nm in cfg.CHANNEL_NAMES[:n_ch]
               for k in ("sum", "mean", "bright_n", "bright_frac", "sig",
                         "mean_minus_contra", "bright_frac_minus_contra")])
    with open(out / "readout.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows_out)

    struct_note = (f"labels and names index the cached Allen structure graph "
                   f"({len(struct)} regions)")
    summary = dict(brain=a.brain, age=mf["age"], n_channels=n_ch,
                   tilt_from=params["tilt_from"],
                   channels_note=(f"dapi (registration) = channel "
                                  f"{mf['dapi_channel']} of the TIFFs, signal "
                                  f"= channel {mf['signal_channel']}, numbered "
                                  f"from 1 as sections.csv does; not verified"),
                   bright_def=(f"bright px = value > tissue median + "
                               f"{cfg.READOUT_BRIGHT_K:g}*MAD (per section, "
                               "per channel); sig = sum of value above the "
                               "median"),
                   contra_def=("<ch>_mean_minus_contra / _bright_frac_minus_"
                               "contra = this hemisphere minus the same region "
                               "in the other hemisphere of the same section; "
                               f"blank under {cfg.READOUT_MIN_PX} px on either "
                               "side"),
                   hemisphere_note=("split at the atlas ML midline; 'asr' "
                                    "volume, ML index 0 = RIGHT; confirmed "
                                    "on test brains with a known signal "
                                    "side"),
                   labels=("labels/<section file>: Allen-graph index per "
                           "native pixel, uint16, in the file's own "
                           "orientation, the same index in every brain; "
                           "labels/legend.csv lists it, readout.csv carries "
                           "it as label_value"),
                   px_um=px_um, n_rows=len(rows_out),
                   n_unique_regions=int(len({r["region_id"]
                                             for r in rows_out})),
                   review_frames=[f["frame"] for f in frames_out
                                  if f["qc"] == "review"],
                   structures=struct_note, warnings=warns,
                   secs=round(time.time() - t0, 1))
    (out / "readout.json").write_text(json.dumps(
        dict(summary=summary, frames=frames_out), indent=1), encoding="utf-8")

    for wmsg in warns:
        print(f"  !! {wmsg}", flush=True)
    qc_image(a.brain, ref, verdict, labels_fx, fields, masks_w, mf,
             frames_out, summary, out, params, vshape)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def qc_image(brain, ref, verdict, labels_fx, fields, masks_w, mf,
             frames_out, summary, out, params, vshape):
    """Per section: measured channel (working-res display) under the warped
    region boundaries -- the visual proof labels landed on the right tissue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work_um, block = mf["work_um"], mf["block"]
    n = len(ref["sections"])
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    nc, nr = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(nr, nc, figsize=(3.9 * nc, 3.1 * nr + 1.5),
                             gridspec_kw=dict(hspace=0.34, wspace=0.06))
    for ax in np.ravel(axes):
        ax.axis("off")
    fstat = {f["frame"]: f for f in frames_out}

    for r in ref["sections"]:
        i = r["frame"]
        e = invert_field(fields[i])
        hh, ww = masks_w[i].shape
        yy, xx = np.mgrid[0:hh, 0:ww]
        wx_c, wy_c = frame_to_canvas_pts(xx.ravel().astype(np.float64),
                                         yy.ravel().astype(np.float64),
                                         r["centre_px"], work_um,
                                         r["theta_deg"], r["t_canvas_px"])
        vx, vy = apply_field(e, wx_c, wy_c)
        ix = np.clip(np.rint(vx).astype(np.int64), 0, cv.W - 1)
        iy = np.clip(np.rint(vy).astype(np.int64), 0, cv.H - 1)
        inb = (vx >= -0.5) & (vx <= cv.W - 0.5) & (vy >= -0.5) \
            & (vy <= cv.H - 0.5)
        lw = np.where(inb, labels_fx[i][iy, ix], 0).reshape(hh, ww)
        lw[~masks_w[i]] = 0
        edge = np.zeros((hh, ww), bool)
        edge[:-1] |= lw[:-1] != lw[1:]
        edge[:, :-1] |= lw[:, :-1] != lw[:, 1:]
        edge &= lw > 0

        sec = mf["sections"][i]
        _, signal = cio.read_dapi_signal(
            pathlib.Path(mf["source"]) / sec["file"], mf, sec["mirrored"])
        m = cio.block_mean(signal, block)
        meas = np.zeros((hh, ww), np.float32)    # padded like s01's arrays
        meas[:m.shape[0], :m.shape[1]] = m
        pos = meas[meas > 0]
        g = np.clip(meas / (np.percentile(pos, 99.0) if pos.size else 1), 0, 1)
        rgb = np.dstack([g, g, g])
        rgb[edge] = (1.0, 0.15, 0.15)
        ax = np.ravel(axes)[i]
        ax.imshow(rgb)
        aH, bH, c0H, cmlH = hemi_coeffs(params, vshape, r["z_mm"],
                                        r["plane_shift_dy_dx"])
        mlw = (aH * vx + bH * vy + c0H).reshape(hh, ww)
        ax.contour(np.where(masks_w[i], mlw, np.nan), levels=[cmlH],
                   colors="#1f2937", linewidths=0.8, linestyles="--")
        st = fstat[i]
        bad = verdict[i] == "review"
        ax.set_title(f"section {num[i]}"
                     + ("  ** QC: REVIEW **" if bad else "")
                     + f"\n{st['n_regions']} regions, "
                       f"{st['labeled_frac']:.0%} of tissue labeled",
                     fontsize=9, color="#c62828" if bad else "black")

    fig.suptitle(
        f"s05 readout -- {summary['brain']} ({mf['age']})  |  signal (channel "
        f"{mf['signal_channel']}) with atlas region boundaries transported into "
        "native section space; intensities summed per region per channel, "
        "never resampled\nred-titled sections are s04 review flags: measured "
        f"but untrusted.  dashed = atlas midline (animal R left of it).  "
        f"{summary['structures']}.",
        fontsize=10.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "QC_s05_readout.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    main()
