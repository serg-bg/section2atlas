"""Stage 2 -- joint (z, theta) pose search for every section of one brain.

For each section: render it onto the atlas canvas at every candidate in-plane
rotation (theta in +-45 deg, the input contract) and score it with mutual
information against atlas planes over the full z range.  z and theta are searched
JOINTLY because they are confounded (measured: ~0.7 mm of z error flips the best
theta by 180 deg).

WHAT IS SEARCHED AND WHAT IS NOT
--------------------------------
  z          searched, 0.1 mm grid over the whole atlas
  theta      searched, 5 deg grid, +-45 deg (contract kills the 180-flip rival);
             a section whose MI profile over theta is flat (contrast below
             cfg.THETA_CONTRAST_MIN: a round brainstem piece) gets theta 0,
             the contract's dorsal-up prior, instead of the argmax noise
  tilt       NOT searched here -- per-brain constants from cio.load_tilt:
             the blind s02t search result when present, else the angles
             from sections.csv (provenance recorded in pose.json)
  position   NOT searched, but not assumed either: for every (z, theta) the
             section is placed at the translation that maximises OVERLAP of its
             tissue mask with the plane's tissue mask (FFT cross-correlation,
             quarter resolution).  Plain centroid-on-centroid was tried first
             and is systematically wrong for physically incomplete sections,
             whose tissue centroid is not the section's anatomical centre.
  size       NOT searched -- physical, from the TIFF pixel size

BRAIN-LEVEL CONSTRAINT
----------------------
Sections are a cut series in frame order (input contract), so the per-section
z-profiles are combined by a dynamic program that maximises total MI subject to
strictly increasing z (min gap Z_GAP_MIN_MM).  The plane-search experiment showed
per-section argmaxes COLLIDE (two sections claiming one plane); this is the
repair under test.  Both the unconstrained and the monotonic answers are
reported so the constraint's effect is visible, not hidden.

ORIENTATION VERIFIER (QC, not a chooser)
----------------------------------------
At the assigned z, theta is swept over the full circle.  If the global best lies
outside the contract window by a clear margin, the section is FLAGGED -- a
violated contract must fail loudly, never be silently "fixed".

Validation: recovered ABBA z is reported per section when available.  It is
never used by the search.

Usage:
  section2atlas stage s02 <brain>
"""
import argparse
import contextlib
import json
import multiprocessing as mp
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
from section2atlas.core import scoring as sc  # noqa: E402
from section2atlas.core import shared  # noqa: E402

from section2atlas import abba_reslice as ar  # noqa: E402

H, W = cfg.CANVAS_HW

ZS = np.arange(cfg.Z_MIN_MM, cfg.Z_MAX_MM + 1e-9, cfg.Z_STEP_MM)
THETAS = np.arange(-cfg.THETA_WINDOW_DEG, cfg.THETA_WINDOW_DEG + 1e-9,
                   cfg.THETA_STEP_DEG)
FULL = np.arange(-180.0, 180.0, cfg.THETA_STEP_DEG)
IT0 = int(np.argmin(np.abs(THETAS)))            # the grid index of theta 0
assert abs(THETAS[IT0]) < 1e-9, "the theta grid must contain 0 deg"

# ------------------------------------------------------------ worker inputs
# Workers start as empty processes on every OS ("spawn"; Windows has no
# fork), so everything a worker reads is handed over explicitly: the
# sections and the atlas planes sit in shared memory (core/shared.py) and
# each task attaches to them by name.

class Sections:
    """The s01 stack, hot-pixel clipped once: a single bright fibre would
    otherwise own two MI bins."""

    def __init__(self, imgs, masks, centroids, work_um):
        self.imgs, self.masks = imgs, masks          # (n, h, w) float32, bool
        self.centroids, self.work_um = centroids, work_um
        self.n = len(imgs)

    @classmethod
    def load(cls, s01, mf):
        with np.load(s01 / "sections.npz") as z:
            raw, masks = z["imgs"], z["masks"]
        imgs = []
        for im in raw:
            pos = im[im > 0]
            imgs.append(np.clip(im, 0, np.percentile(pos, 99.5))
                        if pos.size else im)
        return cls(np.stack(imgs), masks,
                   [r["centroid_px"] for r in mf["sections"]], mf["work_um"])


class Planes:
    """Digitised atlas planes at one tilt, one per z.  pidx (nz, H*W) uint8:
    MI bin per canvas pixel; pok (nz,): plane usable; pmq (nz, hq, wq):
    rfft2 of the quarter-resolution tissue mask, for the overlap search."""

    def __init__(self, pidx, pok, pmq):
        self.pidx, self.pok, self.pmq = pidx, pok, pmq
        self.nz = len(pok)

    @classmethod
    def empty(cls, nz):
        hq, wq = np.fft.rfft2(cv.quarter(np.zeros((H, W)))).shape
        return cls(np.zeros((nz, H * W), np.uint8), np.zeros(nz, bool),
                   np.zeros((nz, hq, wq), np.complex128))

    def fill(self, vol, rx_rad, ry_rad, zs=ZS):
        """Slice, centre and digitise the plane at every z of `zs`, in place."""
        if len(zs) != self.nz:
            raise ValueError(f"{len(zs)} z values for {self.nz} planes")
        for iz, zmm in enumerate(zs):
            p = ar.slice_atlas(vol, rx_rad, ry_rad, float(zmm),
                               out_shape=(H, W), out_px_um=cfg.CANVAS_UM)
            sh = cv.centre_shift(p)
            if sh is None:
                self.pidx[iz], self.pok[iz], self.pmq[iz] = 0, False, 0
                continue
            pc = cv.shift_img(p, *sh)
            d, ok = sc.digitize(pc, cfg.MI_BINS)
            self.pidx[iz], self.pok[iz] = d.astype(np.uint8), ok
            self.pmq[iz] = np.fft.rfft2(cv.quarter(pc > 0))

    def arrays(self):
        return dict(pidx=self.pidx, pok=self.pok, pmq=self.pmq)


class ThetaView:
    """Everything reusable about one section at one rotation.

    The intensity view is MASKED TO TISSUE before scoring.  The raw frames sit
    on a bright acquisition-tile background inside a black canvas; the atlas
    planes are tissue-on-black.  Leaving the tile in hands MI a spurious term
    (tile ring vs plane silhouette) that measurably biased z on sections whose
    physical size matches the atlas to 1-2 % -- the plane, not the tissue, was
    being fitted to the tile."""

    def __init__(self, sec, i, theta):
        img = cv.render(sec.imgs[i], sec.centroids[i], sec.work_um, theta)
        m = cv.render(sec.masks[i], sec.centroids[i], sec.work_um, theta,
                      is_mask=True)
        self.dig = sc.digitize(np.where(m, img, 0.0),
                               cfg.MI_BINS)[0].astype(np.uint8).reshape(H, W)
        mq = cv.quarter(m)
        self.fmask = np.fft.rfft2(mq)
        self.shape_q = mq.shape


def best_shift(fplane_q, view):
    """Translation (canvas px) maximising mask overlap, by cross-correlation."""
    c = np.fft.irfft2(fplane_q * np.conj(view.fmask), s=view.shape_q)
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    hq, wq = view.shape_q
    if iy > hq // 2:
        iy -= hq
    if ix > wq // 2:
        ix -= wq
    return iy * cv.Q, ix * cv.Q


def score_at(planes, iz, view):
    """MI of the view against plane iz, at the best-overlap translation."""
    if not planes.pok[iz]:
        return 0.0, (0, 0)
    dy, dx = best_shift(planes.pmq[iz], view)
    d = cv.shift_img(view.dig, dy, dx)
    return sc.mi_binned(planes.pidx[iz], d.ravel(), cfg.MI_BINS), (dy, dx)


def surface(sec, planes, i, label=None):
    """(z, theta) MI surface for one section, plus the translation per cell.
    `label` names the section in the progress line (the run passes the
    section number; without it the line says the frame index)."""
    t0 = time.time()
    views = [ThetaView(sec, i, th) for th in THETAS]
    S = np.zeros((planes.nz, len(THETAS)))
    T = np.zeros((planes.nz, len(THETAS), 2), np.int16)
    for iz in range(planes.nz):
        for it, v in enumerate(views):
            S[iz, it], T[iz, it] = score_at(planes, iz, v)
    print(f"  {label or f'frame {i}'} surface done ({time.time()-t0:.0f} s)",
          flush=True)
    return i, S, T


def theta_pick(profile):
    """Grid index of theta for one section from its in-window MI profile at
    the assigned z, with the profile's contrast (1 - min/max) and whether MI
    resolved theta at all.  On a round brainstem piece the profile is flat --
    every theta within a few % of the max -- and its argmax is noise: two
    such pieces of P7_brain1 picked the +-45 deg window edge, 45 deg
    from the human's pose and beyond s03's affine basin.  Flat -> theta 0,
    the input contract's dorsal-up prior."""
    profile = np.asarray(profile, np.float64)
    top = float(profile.max())
    contrast = 1.0 - float(profile.min()) / top if top > 0 else 0.0
    resolved = contrast >= cfg.THETA_CONTRAST_MIN
    return (int(profile.argmax()) if resolved else IT0), contrast, resolved


def verifier(sec, planes, i, iz):
    """Full-circle theta sweep at the assigned z: contract-violation detector."""
    if not planes.pok[iz]:
        return None
    return np.array([score_at(planes, iz, ThetaView(sec, i, th))[0]
                     for th in FULL])


def _surface_task(i, ref, centroids, work_um, quiet, label):
    """Pool task: attach to the shared arrays and score one section."""
    with shared.attached(ref) as a:
        return _surface_attached(i, a, centroids, work_um, quiet, label)


def _surface_attached(i, a, centroids, work_um, quiet, label):
    # its own frame, so the views are gone before shared.attached() closes
    sec = Sections(a["imgs"], a["masks"], centroids, work_um)
    planes = Planes(a["pidx"], a["pok"], a["pmq"])
    if not quiet:
        return surface(sec, planes, i, label)
    # the tilt search runs this ~150 x n times; the progress lines would
    # drown its log.  Errors still propagate.
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        return surface(sec, planes, i)


class Searcher:
    """One pool of spawn workers plus shared-memory copies of what they read.

    The sections are copied once.  The planes are published again every
    time the tilt changes (the tilt search does that ~150 times per brain)
    into the same blocks, so the pool and the blocks live for the whole run.
    Use as a context manager; `planes` holds the owner's plain copies and
    stays usable after the block."""

    def __init__(self, sec, nz, workers):
        self.sec = sec
        self.planes = Planes.empty(nz)
        self.shm = shared.Shared(dict(imgs=sec.imgs, masks=sec.masks,
                                      **self.planes.arrays()))
        self.pool = mp.get_context("spawn").Pool(workers)

    def set_tilt(self, vol, rx_rad, ry_rad):
        self.planes.fill(vol, rx_rad, ry_rad)
        self.publish_planes()

    def publish_planes(self):
        """Copy `planes` into the workers' shared memory."""
        for k, v in self.planes.arrays().items():
            self.shm.put(k, v)

    def surfaces(self, quiet=False, labels=None):
        """S (n, nz, T) MI and TR (n, nz, T, 2) translation, every section.
        `labels`: frame -> what the progress line calls the section."""
        sec = self.sec
        res = self.pool.starmap(_surface_task, [
            (i, self.shm.ref, sec.centroids, sec.work_um, quiet,
             labels[i] if labels else None)
            for i in range(sec.n)])
        return np.stack([r[1] for r in res]), np.stack([r[2] for r in res])

    def close(self, error=False):
        """Shut the pool down; `error` (an exception, Ctrl-C) terminates the
        workers instead of waiting for them, since a join would wait for
        tasks that will never finish."""
        if error:
            self.pool.terminate()
        else:
            self.pool.close()
            self.pool.join()
        self.shm.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(error=exc_type is not None)

def monotonic_assign(P, gap_steps):
    """Max total profile score subject to strictly increasing z (>= gap_steps).
    Plain DP; reported alongside the unconstrained argmax so the constraint's
    effect is visible."""
    n, Z = P.shape
    f = np.full((n, Z), -np.inf)
    back = np.zeros((n, Z), int)
    f[0] = P[0]
    for i in range(1, n):
        best, barg = -np.inf, 0
        for z in range(Z):
            zp = z - gap_steps
            if zp >= 0 and f[i - 1][zp] > best:
                best, barg = f[i - 1][zp], zp
            f[i][z] = P[i][z] + best
            back[i][z] = barg
    idx = [int(np.argmax(f[-1]))]
    for i in range(n - 1, 0, -1):
        idx.append(back[i][idx[-1]])
    return idx[::-1]


def _num(v, spec):
    """format(v, spec), or a right-aligned n/a of the same width (a blind run
    has no CSV z to compare against)."""
    if v is not None:
        return format(v, spec)
    return format("n/a", f">{spec.lstrip('+').split('.')[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("brain")
    ap.add_argument("--plane", choices=("search", "given"), default="search",
                    help="'given': take the atlas plane from sections.csv "
                         "-- the tilt and each section's z, via the s01 "
                         "manifest -- and search only theta/translation")
    a = ap.parse_args()
    t0 = time.time()

    s01 = cfg.stage_dir(a.brain, "s01")
    mf = json.loads((s01 / "manifest.json").read_text(encoding="utf-8"))
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    params = cio.load_tilt(a.brain)
    given = a.plane == "given"
    if given:
        # every later stage reads the tilt through load_tilt too, so the
        # human's tilt must be what it returns: no s02t result may exist in
        # this runs directory (use a separate one, e.g. S2A_RUNS)
        if not params["tilt_from"].startswith("sections.csv"):
            raise SystemExit(
                f"FATAL: --plane given needs the tilt from sections.csv, but "
                f"load_tilt returned {params['tilt_from']!r} -- run given-"
                f"plane mode in a runs directory without an s02t result")
        if any(s.get("z_mm") is None for s in mf["sections"]):
            raise SystemExit("FATAL: --plane given needs a z_mm for every "
                             "section in the s01 manifest")
        print("PLANE GIVEN: tilt and per-section z from sections.csv (via "
              "the s01 manifest); only theta/translation are searched",
              flush=True)
    sec = Sections.load(s01, mf)
    n = sec.n

    print(f"{a.brain}: rendering {len(ZS)} atlas planes at tilt rotX "
          f"{params['rotationX_deg']:+.1f}, rotY "
          f"{params['rotationY_deg']:+.1f} ({params['tilt_from']})",
          flush=True)
    vol = cio.load_atlas(mf["age"])
    with Searcher(sec, len(ZS), min(n, 12)) as srch:
        srch.set_tilt(vol, params["rotationX_rad"], params["rotationY_rad"])
        del vol
        print(f"  planes ready ({time.time()-t0:.0f} s); searching "
              f"{len(ZS)}x{len(THETAS)} per section on {min(n, 12)} workers",
              flush=True)
        S, TR = srch.surfaces(                    # (n, Z, T), (n, Z, T, 2)
            labels={i: f"section {num[i]:2d}" for i in range(n)})
    planes = srch.planes

    P = S.max(axis=2)                                 # per-section z profile
    raw_iz = P.argmax(axis=1)
    gap = max(1, int(np.ceil(cfg.Z_GAP_MIN_MM / cfg.Z_STEP_MM - 1e-9)))
    if given:
        # theta/translation are read off the grid plane nearest the human's
        # z (<= half a z step away); the pose records the human's exact z,
        # which s03/s05 slice at.  raw_iz keeps what the blind search would
        # have picked, for the record.
        mono_iz = [int(round((s["z_mm"] - cfg.Z_MIN_MM) / cfg.Z_STEP_MM))
                   for s in mf["sections"]]
        if any(iz < 0 or iz >= len(ZS) for iz in mono_iz):
            raise SystemExit("FATAL: a given z lies outside the atlas z grid")
    else:
        mono_iz = monotonic_assign(P, gap)

    rows, vcurves = [], []
    for i in range(n):
        iz = mono_iz[i]
        it, contrast, resolved = theta_pick(S[i, iz])
        vc = verifier(sec, planes, i, iz)
        vcurves.append(vc if vc is not None else np.zeros(len(FULL)))
        flag, tg, marg = False, None, None
        if vc is not None and resolved:
            # a profile flat over the window is flat over the circle too:
            # the sweep cannot tell a contract violation from noise there
            g = int(vc.argmax())
            tg = float(FULL[g])
            inwin = np.abs(FULL) <= cfg.THETA_WINDOW_DEG
            rng = vc.max() - vc.min()
            marg = float((vc[g] - vc[inwin].max()) / rng) if rng else 0.0
            flag = (abs(tg) > cfg.THETA_WINDOW_DEG + cfg.THETA_STEP_DEG
                    and marg > 0.05)
        zt = mf["sections"][i].get("z_mm")
        dy, dx = int(TR[i, iz, it, 0]), int(TR[i, iz, it, 1])
        rows.append(dict(
            frame=i, label=mf["sections"][i]["label"],
            theta_deg=float(THETAS[it]),
            theta_resolved=bool(resolved), theta_contrast=round(contrast, 4),
            theta_mi_deg=float(THETAS[int(S[i, iz].argmax())]),
            z_mm=float(zt) if given else float(ZS[iz]),
            z_raw_mm=float(ZS[raw_iz[i]]),
            t_canvas_px=[dx, dy], mi=float(S[i, iz, it]),
            ver_theta_global=tg, ver_outside_margin=marg, ver_flag=bool(flag),
            z_true_mm=zt,
            dz_mm=(round((float(zt) if given else float(ZS[iz])) - zt, 3)
                   if zt is not None else None),
            dz_raw_mm=round(float(ZS[raw_iz[i]]) - zt, 3) if zt is not None
            else None))

    out = cfg.stage_dir(a.brain, "s02")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "surfaces.npz", S=S.astype(np.float32),
                        T=TR, zs=ZS, thetas=THETAS, full_thetas=FULL,
                        verifier=np.stack(vcurves).astype(np.float32))
    summary = dict(brain=a.brain, age=mf["age"],
                   tilt_from=params["tilt_from"],
                   rotX_deg=params["rotationX_deg"],
                   rotY_deg=params["rotationY_deg"],
                   theta_window_deg=cfg.THETA_WINDOW_DEG,
                   theta_contrast_min=cfg.THETA_CONTRAST_MIN,
                   n_theta_prior=sum(not r["theta_resolved"] for r in rows),
                   z_gap_min_mm=cfg.Z_GAP_MIN_MM,
                   placement="mask-overlap translation per candidate",
                   plane=("GIVEN: tilt and per-section z from sections.csv "
                          "via the s01 manifest; theta/translation searched"
                          if given else "searched (z grid + monotonic DP)"),
                   secs=round(time.time() - t0, 1))
    dz = [abs(r["dz_mm"]) for r in rows if r["dz_mm"] is not None]
    dzr = [abs(r["dz_raw_mm"]) for r in rows if r["dz_raw_mm"] is not None]
    if dz:
        summary.update(
            median_abs_dz_mm=round(float(np.median(dz)), 3),
            max_abs_dz_mm=round(float(np.max(dz)), 3),
            n_within_025=int(np.sum(np.array(dz) <= 0.25)),
            n_within_050=int(np.sum(np.array(dz) <= 0.50)),
            median_abs_dz_raw_mm=round(float(np.median(dzr)), 3),
            n_raw_within_025=int(np.sum(np.array(dzr) <= 0.25)))
    (out / "pose.json").write_text(json.dumps(
        dict(summary=summary, sections=rows), indent=1), encoding="utf-8")

    print(f"\n{'sec':>4} {'z_true':>7} {'z_raw':>7} {'z_mono':>7} {'dz_raw':>7} "
          f"{'dz':>7} {'theta':>6} {'ctr':>5} {'verifier':>18}")
    for r in rows:
        ver = ("FLAG " + f"{r['ver_theta_global']:+.0f}deg" if r["ver_flag"]
               else "ok" if r["theta_resolved"] else "no evidence")
        print(f"{num[r['frame']]:>4} "
              f"{_num(r['z_true_mm'], '7.2f')} {r['z_raw_mm']:7.2f} "
              f"{r['z_mm']:7.2f} {_num(r['dz_raw_mm'], '+7.2f')} "
              f"{_num(r['dz_mm'], '+7.2f')} "
              f"{r['theta_deg']:+5.0f}{' ' if r['theta_resolved'] else '*'} "
              f"{r['theta_contrast']:5.2f} {ver:>18}")
    prior = [r for r in rows if not r["theta_resolved"]]
    if prior:
        print(f"  * flat MI rotation profile (contrast < "
              f"{cfg.THETA_CONTRAST_MIN}): theta set to 0 deg, the dorsal-up "
              f"prior; MI alone would have picked "
              + ", ".join(f"{r['theta_mi_deg']:+.0f}" for r in prior) + " deg")
    if dz:
        print(f"\n  |dz| median {summary['median_abs_dz_mm']:.2f} mm, max "
              f"{summary['max_abs_dz_mm']:.2f} mm;  <=0.25 mm on "
              f"{summary['n_within_025']}/{len(dz)} (unconstrained: "
              f"{summary['n_raw_within_025']}/{len(dzr)})")
    qc(S, rows, mf, summary, out)
    print(f"\nwrote {out}/  ({time.time()-t0:.0f} s total)", flush=True)


def qc(S, rows, mf, summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    num = {s["frame"]: s["order"] for s in mf["sections"]}
    P = S.max(axis=2)
    fig = plt.figure(figsize=(15.5, 10.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0],
                          height_ratios=[1.0, 0.75], hspace=0.28, wspace=0.16,
                          left=0.065, right=0.985, top=0.865, bottom=0.06)

    # ---- ridgeline: every section's z profile, truth vs chosen --------------
    ax = fig.add_subplot(gs[:, 0])
    for i in range(n):
        p = P[i]
        pn = (p - p.min()) / (p.max() - p.min() + 1e-12)
        y0 = (n - 1 - i) * 1.15
        ax.plot(ZS, y0 + pn, lw=1.1, color="#455a64")
        r = rows[i]
        if r["z_true_mm"] is not None:
            ax.plot([r["z_true_mm"]] * 2, [y0, y0 + 1.0], color="#00acc1",
                    lw=2.2, alpha=0.9)
        good = r["dz_mm"] is not None and abs(r["dz_mm"]) <= 0.3
        iz = int(round((r["z_mm"] - cfg.Z_MIN_MM) / cfg.Z_STEP_MM))
        ax.plot(r["z_mm"], y0 + pn[iz], "o", ms=7,
                color="#2e7d32" if good else "#c62828", zorder=5)
        if r["z_raw_mm"] != r["z_mm"]:
            izr = int(round((r["z_raw_mm"] - cfg.Z_MIN_MM) / cfg.Z_STEP_MM))
            ax.plot(r["z_raw_mm"], y0 + pn[izr], "o", ms=7, mfc="none",
                    color="#757575", zorder=4)
        ax.text(cfg.Z_MIN_MM - 0.15, y0 + 0.45, f"section {num[i]}", ha="right",
                va="center", fontsize=9)
    ax.set_xlim(cfg.Z_MIN_MM - 1.6, cfg.Z_MAX_MM)
    ax.set_yticks([])
    ax.set_xlabel("atlas plane z (mm)")
    ax.set_title("per-section MI profile over z (best theta at each z)\n"
                 "cyan bar = ABBA truth   dot = chosen (green <=0.3 mm, red "
                 "beyond)   open grey = unconstrained pick, where different",
                 fontsize=10, loc="left")

    # ---- dz bars -------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(n)
    dzr = [r["dz_raw_mm"] if r["dz_raw_mm"] is not None else np.nan for r in rows]
    dzm = [r["dz_mm"] if r["dz_mm"] is not None else np.nan for r in rows]
    ax.bar(xs - 0.2, dzr, 0.38, color="#b0bec5", label="unconstrained")
    ax.bar(xs + 0.2, dzm, 0.38, color="#1565c0", label="monotonic (used)")
    for y in (0.25, -0.25):
        ax.axhline(y, color="#2e7d32", lw=0.9, ls="--", alpha=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs, [num[i] for i in xs])
    ax.set_xlabel("section")
    ax.set_ylabel("z error vs ABBA truth (mm)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("z error; green dashes = +-0.25 mm", fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    # ---- text verdict --------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    nf = sum(r["ver_flag"] for r in rows)
    lines = [f"{'sec':>4} {'theta':>7} {'z':>7} {'dz':>7}  verifier"]
    for r in rows:
        ver = (f"FLAG (global best {r['ver_theta_global']:+.0f} deg)"
               if r["ver_flag"] else "ok" if r["theta_resolved"]
               else "no evidence")
        dzs = f"{r['dz_mm']:+7.2f}" if r["dz_mm"] is not None else "    n/a"
        lines.append(f"{num[r['frame']]:>4} {r['theta_deg']:+6.0f}"
                     f"{' ' if r['theta_resolved'] else '*'} {r['z_mm']:7.2f} "
                     f"{dzs}  {ver}")
    if summary["n_theta_prior"]:
        lines.append(f"\n* flat MI profile over theta (contrast < "
                     f"{cfg.THETA_CONTRAST_MIN}): 0 deg = dorsal-up prior")
    txt = "\n".join(lines)
    if "median_abs_dz_mm" in summary:
        txt += (f"\n\n|dz| median {summary['median_abs_dz_mm']:.2f} mm, "
                f"max {summary['max_abs_dz_mm']:.2f} mm\n"
                f"<=0.25 mm: {summary['n_within_025']}/{len(rows)} monotonic, "
                f"{summary['n_raw_within_025']}/{len(rows)} unconstrained\n"
                f"orientation verifier flags: {nf}/{len(rows)}")
    ax.text(0, 1, txt, transform=ax.transAxes, va="top", family="monospace",
            fontsize=8.8, linespacing=1.45)

    fig.suptitle(
        f"s02 pose search -- {summary['brain']} ({mf['age']})  |  joint (z, "
        f"theta) MI grid, theta in +-{cfg.THETA_WINDOW_DEG:.0f} deg (input "
        f"contract), z {cfg.Z_MIN_MM}-{cfg.Z_MAX_MM} mm @ {cfg.Z_STEP_MM} mm\n"
        f"tilt rotX {summary['rotX_deg']:+.1f}, rotY "
        f"{summary['rotY_deg']:+.1f} ({summary['tilt_from']}).  Position = "
        f"best mask overlap per candidate, size = physical.  ABBA z shown "
        f"for validation only; the search never sees it.",
        fontsize=10.5, x=0.065, ha="left")
    fig.savefig(out / "QC_s02_pose.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    main()
