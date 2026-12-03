"""Similarity scores and tissue segmentation.

`tissue_mask` is copied verbatim from the verified registration experiments:
Otsu threshold, morphological clean-up, largest connected component, hole
fill.  Do not "improve" it casually -- every measured tolerance of those
experiments was produced with exactly this mask.
"""
import numpy as np
from scipy import ndimage as ndi


def ncc(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else np.nan


def digitize(x, nb=64):
    """Bin one image into `nb` equal bins over its own range (hoisted out of the
    MI loop: every plane and every section view is reused thousands of times)."""
    x = np.asarray(x, np.float64).ravel()
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros(x.size, np.int32), False
    i = ((x - lo) / (hi - lo) * nb).astype(np.int32)
    np.clip(i, 0, nb - 1, out=i)
    return i, True


def mi_binned(ai, bi, nb=64):
    """Mutual information in nats from two pre-digitised images."""
    j = np.bincount(ai.astype(np.intp) * nb + bi, minlength=nb * nb).reshape(nb, nb)
    p = j / j.sum()
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def _otsu_thr(v):
    lo, hi = np.percentile(v, [2, 98])
    h_, e_ = np.histogram(np.clip(v, lo, hi), bins=256)
    p = h_.astype(float) / max(h_.sum(), 1)
    w_ = np.cumsum(p)
    cen = (e_[:-1] + e_[1:]) / 2
    m0 = np.cumsum(p * cen)
    mT = m0[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (mT * w_ - m0) ** 2 / (w_ * (1 - w_))
    return cen[int(np.nanargmax(sb))]


def tissue_mask(x):
    """Otsu + largest component + hole fill.  Verbatim from the experiments."""
    v = x[x > 0]
    if v.size < 100:
        return np.zeros(x.shape, bool)
    m = x > _otsu_thr(v)
    m = ndi.binary_opening(ndi.binary_closing(m, np.ones((5, 5))), np.ones((3, 3)))
    lab, n = ndi.label(m)
    if n:
        sz = ndi.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        m = lab == 1 + int(np.argmax(sz))
    return ndi.binary_fill_holes(m)


def ingest_mask(x):
    """Tissue mask for ingestion stats, matching, the s04 area gate and the s05
    readout (`tissue_mask` above stays verbatim; the registration experiments'
    tolerances were measured with it).

    Otsu on LOG intensity seeds the mask; the seed then grows (hysteresis) into
    every connected pixel above a lower threshold halfway down to the background
    floor.  Raw-intensity Otsu, which this replaces, sat at 140-215 counts on
    P7_brain1 against a flat background of 107 and ventral tissue at 110-130:
    it cut the dim half off four sections and kept 3 of 16 mm2 of a fifth, and
    on cerebellum it seeds only the folia (2026-10-24).  Checked on 251 sections
    from 15 brains at 20 um/px: never smaller than the old mask, 186 within 5 %,
    the rest the cases above and tile backgrounds left out.

    Three hardenings, all observed failing on real data:

    * Acquisition images have THREE intensity levels -- black canvas, bright
      tile background, tissue -- and when the tissue barely clears the tile
      background, Otsu on the positive pixels splits canvas-vs-tile and returns
      the tile rectangle as "tissue".  Detection: a genuine tissue mask leaves
      the tile-background ring OUTSIDE (26-64 % of positive pixels on every
      correctly-masked image measured), a tile mask leaves almost nothing
      (3.6-3.7 % on the two observed failures, P14_brain2).  Trigger at <10 %,
      then re-run Otsu within the mask.  Shape-based detection (bounding-box
      fill) was tried first and cannot work: a rotated tile and a convex
      section overlap.
    * The growth floor: the lower threshold never drops below median + 3 sigma
      of the pixels outside the seed, sigma taken from their dark half so tissue
      cannot inflate it.  Without the floor the growth floods the tile
      rectangle (P21_brain2, P7_brain3, P14_brain2).
    * Largest-component-only drops detached anatomy (a cerebellum separated from
      the cortex band).  Every component >=20 % of the largest is kept, so
      centroid and size describe the whole section.
    """
    pos = x > 0
    if pos.sum() < 100:
        return np.zeros(x.shape, bool)
    lx = np.log1p(np.clip(x, 0, None))

    def clean(m):
        return ndi.binary_opening(ndi.binary_closing(m, np.ones((5, 5))),
                                  np.ones((3, 3)))

    def components(m):
        lab, n = ndi.label(m)
        if n:
            sz = ndi.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            m = np.isin(lab, 1 + np.flatnonzero(sz >= 0.20 * sz.max()))
        return ndi.binary_fill_holes(m)

    thr = _otsu_thr(lx[pos])
    seed = clean(lx > thr)
    if seed.any() and (pos & ~seed).sum() < 0.10 * pos.sum():   # seed == the tile
        thr = _otsu_thr(lx[seed])
        seed = clean((lx > thr) & seed)
    seed = components(seed)

    out = pos & ~ndi.binary_dilation(seed, iterations=10)
    if out.sum() < 100:                       # all tissue: nothing to grow into
        return seed
    bg = np.median(lx[out])
    dark = lx[out & (lx <= bg)]
    sigma = 1.4826 * np.median(bg - dark) if dark.size > 50 else float(lx[out].std())
    floor = bg + 3.0 * sigma
    low = max(thr - 0.5 * (thr - floor), floor)
    lab, _ = ndi.label(((lx > low) & pos) | seed)
    keep = np.unique(lab[seed])
    return components(clean(np.isin(lab, keep[keep > 0])))
