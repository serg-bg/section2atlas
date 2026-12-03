"""Stage 3 -- elastix refinement from the s02 pose, per section.

fixed  = the atlas plane at the section's assigned z, centred on the canvas
         (identical construction to s02 -- core/canvas.py is the single source
         of truth for this geometry)
moving = the section rendered at the s02 pose (theta, mask-overlap translation,
         physical scale), tissue-masked

Recipe: ABBA's affine at cfg.AFFINE_ITERS iterations + ABBA's B-spline, both
seeded for determinism.  The affine iteration count is the one measured lever
that widens the convergence basin (measured: +-5 deg at 100 iters,
+-10 deg at 2000); the spline budget measurably does not, so it stays at
ABBA's shipped value.

One deviation from the verified experiments, recorded loudly: the MOVING IMAGE
IS TISSUE-MASKED.  The experiments fed views containing the acquisition-tile
background and reproduced ABBA at ~43 um -- but s02 measured that same tile
background biasing MI z-selection by +0.3-0.9 mm, so the pipeline removes it
everywhere rather than let elastix's Mattes MI see a structure the atlas does
not have.

A second deviation, for PARTIAL SECTIONS ONLY: when the pose footprint covers
less than cfg.QC_AREA_RATIO_MIN of the atlas plane, elastix gets a FIXED-image
mask = the pose footprint dilated cfg.REFINE_MASK_PX canvas px (sampled with
RandomSparseMask, the reproducible sampler under a mask).  Without it
Mattes MI rewards covering atlas tissue the piece does not have, and the
affine inflates a brainstem piece 1.7-2.9x over the whole plane
(P7_brain1 rows 11-15, measured against the human's registration).
Complete sections never get a mask: it costs them accuracy (row 1 Dice vs
human 0.99 -> 0.85).  Every section records `growth` = registered footprint /
pose footprint, which s04 gates.

VALIDATION (bolt-on, never used by the pipeline)
------------------------------------------------
Where the compiled ABBA references exist (abba_reference/precomp/<brain>/,
one npz per section, each carrying its own full-res pixel size src_um), every
section's final mapping is compared against the human's ABBA registration at
atlas region boundaries:

  median || T_mine(u) - T_abba_final(u) ||  in um of full-res source pixels,
  over sel = {region boundaries inside the acquisition tile}

T_mine chains: natural canvas -> our centring shift -> elastix warp -> s02 pose
-> working frame px -> rigid frame->acquisition transform (a 90-degree multiple
plus translation, estimated per frame by rotation-swept cross-correlation and
verified by NCC -- the raw-rotated stack was produced from the acquisition
images by exactly such a transform).  The boundaries are evaluated where the
HUMAN put them (true z); our registration ran on its own chosen z.  A wrong
plane therefore shows up as error here, exactly as it would in the readout.

Usage:
  section2atlas stage s03 <brain>
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

for _v in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np                                                 # noqa: E402
from scipy import ndimage as ndi                                   # noqa: E402
from scipy import signal                                           # noqa: E402

from section2atlas import config as cfg  # noqa: E402
from section2atlas.core import canvas as cv  # noqa: E402
from section2atlas.core import io as cio  # noqa: E402
from section2atlas.core import scoring as sc  # noqa: E402

from section2atlas import abba_reslice as ar  # noqa: E402

H, W = cfg.CANVAS_HW
CC2 = cv.CC.reshape(H, W)
RR2 = cv.RR.reshape(H, W)
STRICT = (0, 1, 2, 3, 4, 10)      # full-automatic-ABBA-chain sections of the
                                  # baseline brain (cfg.VALIDATION_BRAIN) ONLY;
                                  # other brains carry per-section nreg instead

def refine(i, fixed, mov, fixed_mask=None, label=None):
    """One elastix run on a (fixed, moving) pair, in a worker process.  itk is
    imported HERE so the parent process never loads it.  `label` names the
    section in the progress line (the run passes the section number)."""
    from section2atlas.core import elastix_recipe as er
    t0 = time.time()
    maps = [er.abba_affine_map(iters=cfg.AFFINE_ITERS), er.abba_bspline_map()]
    res, tp = er.register(fixed, mov, maps, seed=1, fixed_mask=fixed_mask)
    d = er.deformation_field(tp, fixed)
    # self-check: resampling the moving image with the field must reproduce
    # elastix's own resampled output
    chk = ndi.map_coordinates(mov, [RR2 + d[..., 1], CC2 + d[..., 0]],
                              order=1, mode="constant", cval=0.0)
    out = dict(i=i, res=np.asarray(res, np.float32), d=np.asarray(d, np.float32),
               field_check=sc.ncc(res, chk), ncc=sc.ncc(fixed, res),
               secs=time.time() - t0)
    print(f"  {label or f'frame {i}'} registered ({out['secs']:.0f} s, "
          f"ncc {out['ncc']:.3f}, "
          f"field check {out['field_check']:.4f}"
          f"{', fixed mask' if fixed_mask is not None else ''})", flush=True)
    return out


def footprint_growth(pose_mask, field):
    """Registered footprint / pose footprint.  The pose mask is pushed through
    the field exactly as the registered image is (fixed pixel x samples the
    moving image at x + d(x)), so no re-segmentation is involved."""
    rr, cc = np.indices(pose_mask.shape, dtype=np.float32)
    warped = ndi.map_coordinates(pose_mask.astype(np.float32),
                                 [rr + field[..., 1], cc + field[..., 0]],
                                 order=1, mode="constant", cval=0.0) > 0.5
    return float(warped.sum() / pose_mask.sum())


# ------------------------------------------------------------------- validation
def _rot_sign():
    """Determine ndi.rotate's point-map convention NUMERICALLY: a spike at a
    known position, rotated, tells us whether the image transform is
    p_out = R(+phi)(p - c) + c or R(-phi).  Returns the sign to use in
    R = [[cos, -s sin], [s sin, cos]] acting on (x, y).  A convention derived
    at runtime cannot silently be wrong."""
    a = np.zeros((101, 101), np.float32)
    a[30, 70] = 1.0
    b = ndi.rotate(a, 25.0, reshape=False, order=1)
    ry, rx = np.unravel_index(int(np.argmax(b)), b.shape)
    c = 50.0
    th = np.deg2rad(25.0)
    for s in (+1.0, -1.0):
        x2 = np.cos(th) * (70 - c) - s * np.sin(th) * (30 - c) + c
        y2 = s * np.sin(th) * (70 - c) + np.cos(th) * (30 - c) + c
        if abs(x2 - rx) < 1.5 and abs(y2 - ry) < 1.5:
            return s
    raise RuntimeError("could not determine ndi.rotate convention")


def _crop(img, mask, centre, side_px, out=128):
    from section2atlas.core import geometry as geo
    c = geo.crop_norm(img, centre, side_px, out)
    pos = c[c > 0]
    return np.clip(c, 0, np.percentile(pos, 99.0)) if pos.size else c


def estimate_rigid(frame_img, ref_ds, work_um, ref_mask=None):
    """frame (working res) -> acquisition reference (same pitch, verified):
    rotation by an ARBITRARY angle plus translation.  `ref_mask` replaces
    the reference's own ingest mask when the caller has a better one.

    The raw-rotated frames are neither 90-degree rotations nor even plain
    rotations of the acquisitions: the tilted tile rectangles in the s01 QC
    show arbitrary angles, and some sections are additionally MIRRORED --
    flipping is part of standardising the orientation when a section lands on
    the slide upside-down (observed: frames 3 and 10 of P14_brain2, betrayed
    by an artifact hole switching sides while the near-symmetric anatomy still
    overlapped).  So the model is [optional flip] o rotation o translation.

    The crop sweep only BRACKETS the angle: at 128 px the NCC-vs-angle curve
    is flat within ~2 deg, while full-working-res DAPI texture decorrelates
    within ~0.5 deg.  The last word goes to a fine sweep of the full-res
    objective: warp, phase-correlate the residual translation (a raw
    correlation peak sits at zero regardless, pinned by the tile-overlap
    envelope -- observed), and score by NCC over the reference tissue."""
    from section2atlas.core import geometry as geo
    rm = sc.ingest_mask(ref_ds) if ref_mask is None else ref_mask
    rst = geo.mask_stats(rm, work_um)
    rc = None                                  # built once side is known
    s = _rot_sign()
    cr0 = np.array(rst["centroid_px"])
    hh, ww = ref_ds.shape
    gy, gx = np.meshgrid(np.arange(hh, dtype=np.float64),
                         np.arange(ww, dtype=np.float64), indexing="ij")

    best = None
    for mirror in (False, True):
        fimg = frame_img[:, ::-1] if mirror else frame_img
        fm = sc.ingest_mask(fimg)
        fst = geo.mask_stats(fm, work_um)
        side = 1.4 * fst["equiv_diam_mm"] * 1000.0 / work_um
        fc = _crop(fimg, fm, fst["centroid_px"], side)
        if rc is None:
            rc = _crop(ref_ds, rm, rst["centroid_px"], side)
        coarse = np.arange(0.0, 360.0, 2.0)
        v = np.array([sc.ncc(ndi.rotate(fc, t, reshape=False, order=1), rc)
                      for t in coarse])
        # several rotation candidates, not just the best crop match: a
        # near-symmetric section gives two crop peaks ~180 deg apart and the
        # full-image NCC below makes the final choice
        order = np.argsort(v)[::-1]
        cands = []
        for j in order:
            if all(min(abs(coarse[j] - a), 360 - abs(coarse[j] - a)) > 25.0
                   for a in cands):
                cands.append(float(coarse[j]))
            if len(cands) == 3:
                break
        cf = np.array(fst["centroid_px"])
        for t0 in cands:
            for phi in t0 + np.arange(-3.0, 3.01, 0.5):
                th = np.deg2rad(phi)
                S = np.array([[np.cos(th), -s * np.sin(th)],
                              [s * np.sin(th), np.cos(th)]])
                q = np.stack([gx.ravel() - cr0[0], gy.ravel() - cr0[1]])
                p = np.linalg.inv(S) @ q
                a0 = ndi.map_coordinates(fimg, [p[1] + cf[1], p[0] + cf[0]],
                                         order=1, mode="constant",
                                         cval=0.0).reshape(hh, ww)
                dy, dx = phase_shift(ref_ds, a0)
                if abs(dy) > 80 or abs(dx) > 80:
                    dy = dx = 0.0
                ncc_al = sc.ncc(
                    cv_shift_like(a0, int(round(dy)), int(round(dx)))[rm],
                    ref_ds[rm])
                if best is None or ncc_al > best["ncc"]:
                    best = dict(S=S, cf=cf, cr=cr0 + np.array([dx, dy]),
                                rot_deg=float(phi), mirror=mirror,
                                ncc=float(ncc_al))
    return best


_PC_TESTED = False


def phase_shift(b, a):
    """(dy, dx) such that content of `a` moved by (+dy, +dx) matches `b`.
    Phase correlation: sharp delta peak, immune to the overlap envelope.
    The convention is asserted by a runtime self-test on the first call."""
    global _PC_TESTED
    if not _PC_TESTED:
        rng = np.random.default_rng(1)
        t = rng.normal(size=(60, 80)).astype(np.float32)
        ts = cv_shift_like(t, 7, -5)
        dy, dx = _phase_shift_raw(ts, t)
        assert abs(dy - 7) < 0.5 and abs(dx + 5) < 0.5, \
            f"phase_shift convention broken: got ({dy:.1f}, {dx:.1f})"
        _PC_TESTED = True
    return _phase_shift_raw(b, a)


def _phase_shift_raw(b, a):
    fa = np.fft.rfft2(a - a.mean())
    fb = np.fft.rfft2(b - b.mean())
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-12
    c = np.fft.irfft2(r, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    h, w = a.shape

    def sub(v, i, n):
        vm, v0, vp = v[(i - 1) % n], v[i], v[(i + 1) % n]
        den = vm - 2 * v0 + vp
        return i + (0.5 * (vm - vp) / den if den else 0.0)
    dy = sub(c[:, ix], iy, h)
    dx = sub(c[iy, :], ix, w)
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dy), float(dx)


def cv_shift_like(a, dy, dx):
    out = np.zeros_like(a)
    h, w = a.shape
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = a[sy0:sy1, sx0:sx1]
    return out


def validate(i, row, field, img_w, mov_mask, work_um, vdir, sec):
    # the references are keyed by cutting-order index, like i; a CSV that
    # lists fewer sections than ABBA registered would misalign them
    # (validation only -- the pipeline never reads these)
    p = vdir / f"sec{i:02d}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        T_final = z["T_final"]
        sel = z["sel"]
        src_sm = np.asarray(z["src_sm"], np.float32)
        sxp, syp = float(z["sx"]), float(z["sy"])
        src_um = float(z["src_um"])       # THIS brain's full-res pixel size
        nreg = int(z["nreg"])             # 0 = the human never registered it
        empty_tps = int(z["empty_tps"])

    # integer block factor bringing the reference to the working pitch (5 on
    # the 0.977 um brains, 3 on the 1.6 um ones); the pitch of block_g(src_sm)
    # must equal the working pitch, or the rigid model below silently
    # accumulates scale error across the field of view
    g = max(1, round(work_um / (sxp * src_um)))
    ratio = sxp * g * src_um / work_um
    if abs(ratio - 1.0) > 5e-4:
        # the um metric would be scaled wrong: skip THIS section loudly
        # rather than kill the whole brain's s03 -- validation is a bolt-on
        print(f"  !! section {sec:2d}: ref/frame pitch ratio {ratio:.6f} (block "
              f"{g}) -- rigid validation model invalid, um metric SKIPPED",
              flush=True)
        return None

    ref_ds = cio.block_mean(src_sm, g)
    rm = sc.ingest_mask(ref_ds)
    # Otsu on the block-mean reference can lock onto the tissue/bright-
    # structure split instead of background/tissue when the two between-
    # class maxima tie (observed 2026-10-07: P21_brain1 sec17, cerebellum
    # p99.9 = 6.6x median -> mask 0.079 after block-mean vs 0.588 at the
    # reference's native level; the bridge then never locks, align_ncc 0.23).
    # The native-level mask, block-reduced, is the loud fallback; identical
    # masks elsewhere leave every other section's numbers untouched.
    rm_nat = cio.block_mean(sc.ingest_mask(src_sm).astype(np.float32), g) > 0.5
    if rm.mean() < 0.5 * rm_nat.mean():
        print(f"  !! section {sec:2d}: reference mask degenerate after block-mean "
              f"({rm.mean():.3f} of image vs {rm_nat.mean():.3f} at native "
              f"level) -- using the native-level mask", flush=True)
        rm = rm_nat
    rig = estimate_rigid(img_w, ref_ds, work_um, ref_mask=rm)
    u = np.flatnonzero(sel)
    yu, xu = np.divmod(u, W)
    dyc, dxc = row["plane_shift_dy_dx"]
    vx, vy = xu + dxc, yu + dyc
    ok = (vx >= 0) & (vx < W) & (vy >= 0) & (vy < H)
    vx, vy, u = vx[ok], vy[ok], u[ok]

    def chain(warp):
        if warp:
            wx = vx + field[vy, vx, 0]
            wy = vy + field[vy, vx, 1]
        else:
            wx, wy = vx.astype(float), vy.astype(float)
        fx, fy = cv.canvas_to_frame_pts(wx, wy, row["centre_px"], work_um,
                                        row["theta_deg"],
                                        row["t_canvas_px"])
        if rig["mirror"]:
            fx = (img_w.shape[1] - 1) - fx
        # frame working px -> reference (block-5) px, the estimated rigid
        p = rig["S"] @ np.stack([fx - rig["cf"][0], fy - rig["cf"][1]])
        rx, ry = p[0] + rig["cr"][0], p[1] + rig["cr"][1]
        # reference block-g px -> src_sm level px -> full-res source px
        lx = g * rx + (g - 1) / 2.0
        ly = g * ry + (g - 1) / 2.0
        return ((lx + 0.5) * sxp - 0.5), ((ly + 0.5) * syp - 0.5)

    out = {}
    for tag, warp in (("err", True), ("naive", False)):
        fx, fy = chain(warp)
        d = np.hypot(fx - T_final[u, 0], fy - T_final[u, 1]) * src_um
        out[f"{tag}_um"] = round(float(np.median(d)), 1)
        out[f"{tag}_p95_um"] = round(float(np.percentile(d, 95)), 1)
    wx = vx + field[vy, vx, 0]
    wy = vy + field[vy, vx, 1]
    cov = ndi.map_coordinates(mov_mask.astype(np.float32), [wy, wx], order=1)
    out.update(n_sel=int(u.size), sel_covered=round(float((cov > 0.5).mean()), 3),
               nreg=nreg, empty_tps=empty_tps,
               align_rot_deg=round(rig["rot_deg"], 2),
               align_mirror=bool(rig["mirror"]),
               align_ncc=round(rig["ncc"], 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    a = ap.parse_args()
    t0 = time.time()

    s01 = cfg.stage_dir(a.brain, "s01")
    mf = json.loads((s01 / "manifest.json").read_text(encoding="utf-8"))
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    pose = json.loads((cfg.stage_dir(a.brain, "s02") / "pose.json")
                      .read_text(encoding="utf-8"))
    params = cio.load_tilt(a.brain)
    work_um = mf["work_um"]
    with np.load(s01 / "sections.npz") as z:
        raw, masks = z["imgs"], z["masks"]
    imgs_w = []
    for im in raw:
        pos = im[im > 0]
        imgs_w.append(np.clip(im, 0, np.percentile(pos, 99.5))
                      if pos.size else im)
    n = len(imgs_w)

    print(f"{a.brain}: building fixed/moving pairs at the s02 poses", flush=True)
    vol = cio.load_atlas(mf["age"])
    fixed, mov, movmasks, fmasks, rows = [], [], [], [], []
    for r, mrow in zip(pose["sections"], mf["sections"]):
        i = r["frame"]
        plane = ar.slice_atlas(vol, params["rotationX_rad"],
                               params["rotationY_rad"], r["z_mm"],
                               out_shape=(H, W), out_px_um=cfg.CANVAS_UM)
        sh = cv.centre_shift(plane)
        if sh is None:
            raise RuntimeError(f"section {num[i]}: empty atlas plane at z={r['z_mm']}")
        fixed.append(cv.shift_img(plane, *sh).astype(np.float32))
        c = mrow["centroid_px"]
        img = cv.render(imgs_w[i], c, work_um, r["theta_deg"])
        m = cv.render(masks[i], c, work_um, r["theta_deg"], is_mask=True)
        dx, dy = r["t_canvas_px"]
        mv = cv.shift_img(np.where(m, img, 0.0).astype(np.float32), dy, dx)
        mov.append(mv)
        pm = cv.shift_img(m, dy, dx)
        movmasks.append(pm)
        cover = float(pm.sum() / (fixed[-1] > 0).sum())
        partial = cover < cfg.QC_AREA_RATIO_MIN
        fmasks.append(ndi.binary_dilation(pm, iterations=cfg.REFINE_MASK_PX)
                      if partial else None)
        rows.append(dict(frame=i, z_mm=r["z_mm"], theta_deg=r["theta_deg"],
                         t_canvas_px=[dx, dy], plane_shift_dy_dx=list(sh),
                         centre_px=c, z_true_mm=r.get("z_true_mm"),
                         plane_cover=round(cover, 3),
                         fixed_mask_px=cfg.REFINE_MASK_PX if partial else None))
    del vol

    n_masked = sum(f is not None for f in fmasks)
    print(f"  registering {n} sections on {min(n, 12)} workers "
          f"(affine {cfg.AFFINE_ITERS} + ABBA spline, seed 1; {n_masked} "
          f"partial section{'s' if n_masked != 1 else ''} with a fixed mask)",
          flush=True)
    # "spawn" workers start empty on every OS (Windows has no fork), so each
    # task carries its own (fixed, moving) pair explicitly
    with mp.get_context("spawn").Pool(min(n, 12)) as pool:
        res = {o["i"]: o for o in pool.starmap(
            refine, [(i, fixed[i], mov[i], fmasks[i], f"section {num[i]:2d}")
                     for i in range(n)])}
        pool.close()
        pool.join()

    vdir = cio.validation_dir(a.brain)
    if vdir is None:
        print("\n!! um-vs-human metric skipped: "
              + (f"no ABBA references at {cfg.VALIDATION_PRECOMP_ROOT / a.brain}"
                 if cfg.VALIDATION_PRECOMP_ROOT else "S2A_PROJECT is not set"),
              flush=True)
    missing = []
    for i, row in enumerate(rows):
        o = res[i]
        row.update(ncc=round(o["ncc"], 4), field_check=round(o["field_check"], 4),
                   growth=round(footprint_growth(movmasks[i], o["d"]), 3),
                   secs=round(o["secs"], 1))
        if vdir is not None:
            v = validate(i, row, o["d"], imgs_w[i], movmasks[i], work_um,
                         vdir, num[i])
            if v:
                row.update(v)
            else:
                missing.append(i)
    if missing:
        print(f"\n!! {len(missing)}/{n} sections have no usable reference "
              f"(absent npz or invalid pitch, see above) in {vdir}/ "
              f"(sections {[num[i] for i in missing]}) -- excluded from the um metric",
              flush=True)

    out = cfg.stage_dir(a.brain, "s03")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "fields.npz",
                        fields=np.stack([res[i]["d"] for i in range(n)]),
                        registered=np.stack([res[i]["res"] for i in range(n)]),
                        fixed=np.stack(fixed))
    summary = dict(brain=a.brain, age=mf["age"], affine_iters=cfg.AFFINE_ITERS,
                   moving="tissue-masked view at s02 pose",
                   fixed_mask=f"pose footprint dilated {cfg.REFINE_MASK_PX} px "
                              f"on sections covering < {cfg.QC_AREA_RATIO_MIN:.0%}"
                              " of the plane",
                   n_fixed_masked=n_masked,
                   tilt_from=params["tilt_from"],
                   secs=round(time.time() - t0, 1))
    val_rows = [r for r in rows if "err_um" in r]
    if vdir is not None:
        summary.update(n_validated=len(val_rows), n_ref_missing=len(missing),
                       ref_missing_frames=missing)
        if val_rows:
            summary.update(
                median_err_um_validated=round(float(np.median(
                    [r["err_um"] for r in val_rows])), 1),
                max_err_um_validated=round(float(np.max(
                    [r["err_um"] for r in val_rows])), 1),
                median_naive_um_validated=round(float(np.median(
                    [r["naive_um"] for r in val_rows])), 1))
    if a.brain == cfg.VALIDATION_BRAIN and rows and len(val_rows) == len(rows):
        # legacy baseline keys -- the regression anchor for this one brain
        e_all = [r["err_um"] for r in rows]
        e_str = [r["err_um"] for r in rows if r["frame"] in STRICT]
        nv = [r["naive_um"] for r in rows]
        summary.update(median_err_um_strict6=round(float(np.median(e_str)), 1),
                       median_err_um_all12=round(float(np.median(e_all)), 1),
                       max_err_um_all12=round(float(np.max(e_all)), 1),
                       median_naive_um_all12=round(float(np.median(nv)), 1))
    (out / "refine.json").write_text(json.dumps(
        dict(summary=summary, sections=rows), indent=1), encoding="utf-8")

    if val_rows:
        print(f"\n{'sec':>4} {'nreg':>5} {'z_true':>7} {'z_used':>7} "
              f"{'theta':>6} {'naive um':>9} {'final um':>9} {'p95':>7} "
              f"{'ncc':>6} {'align':>7}")
        for r in val_rows:
            zt = (f"{r['z_true_mm']:7.2f}"
                  if r.get("z_true_mm") is not None else "      ?")
            print(f"{num[r['frame']]:>4} {r['nreg']:>5} {zt} {r['z_mm']:7.2f} "
                  f"{r['theta_deg']:+6.0f} {r['naive_um']:9.0f} "
                  f"{r['err_um']:9.0f} {r['err_p95_um']:7.0f} {r['ncc']:6.3f} "
                  f"{r['align_ncc']:7.3f}")
        if "median_err_um_strict6" in summary:
            print(f"\n  median vs human: "
                  f"{summary['median_err_um_strict6']:.0f} um "
                  f"over the 6 strict sections, "
                  f"{summary['median_err_um_all12']:.0f} um over all 12 "
                  f"(floor from experiments: ~125-130 um; failure: >1000 um)")
        else:
            print(f"\n  median vs human: "
                  f"{summary['median_err_um_validated']:.0f} um over "
                  f"{len(val_rows)} validated sections "
                  f"(baseline brain blind: 168 um strict-6; failure: >1000 um)")
    qc(res, rows, summary, out, fixed, num)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def qc(res, rows, summary, out, fixed, num):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    nc, nr = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(nr, nc, figsize=(3.9 * nc, 3.1 * nr + 1.4),
                             gridspec_kw=dict(hspace=0.34, wspace=0.06))
    for ax in np.ravel(axes):
        ax.axis("off")

    def norm(x):
        v = x[x > 0]
        return np.clip(x / (np.percentile(v, 99.5) if v.size else 1), 0, 1)

    for i, r in enumerate(rows):
        ax = np.ravel(axes)[i]
        g = norm(np.asarray(fixed[i]))
        m = norm(res[i]["res"])
        ax.imshow(np.dstack([m, g, m]))
        t = (f"section {num[r['frame']]}  z {r['z_mm']:.2f}  θ {r['theta_deg']:+.0f}°"
             f"  ×{r['growth']:.2f}"
             + (f"  mask {r['fixed_mask_px']} px" if r["fixed_mask_px"] else ""))
        if "err_um" in r:
            t += (f"\nvs human: {r['err_um']:.0f} µm "
                  f"(pose alone {r['naive_um']:.0f})")
        ax.set_title(t, fontsize=9)
    txt = (f"s03 refine — {summary['brain']}  |  elastix, ABBA recipe, affine "
           f"{summary['affine_iters']} iters + spline, seed 1, moving tissue-"
           f"masked, fixed mask on {summary['n_fixed_masked']} partial section(s)"
           f"\ngreen = atlas plane, magenta = registered section, "
           f"× = registered footprint / pose footprint")
    if "median_err_um_strict6" in summary:
        txt += (f"\nmedian error vs the human's registration: "
                f"{summary['median_err_um_strict6']:.0f} µm on the 6 strict "
                f"sections, {summary['median_err_um_all12']:.0f} µm on all 12 "
                f"(pose alone: {summary['median_naive_um_all12']:.0f} µm; "
                f"experiment floor ~125-130 µm; failure >1000 µm)")
    elif summary.get("n_validated"):
        txt += (f"\nmedian error vs the human's registration: "
                f"{summary['median_err_um_validated']:.0f} µm over "
                f"{summary['n_validated']} validated sections"
                + (f" ({summary['n_ref_missing']} without references)"
                   if summary.get("n_ref_missing") else "")
                + f" (pose alone: {summary['median_naive_um_validated']:.0f} "
                  f"µm; failure >1000 µm)")
    fig.suptitle(txt, fontsize=10.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "QC_s03_refine.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    main()
