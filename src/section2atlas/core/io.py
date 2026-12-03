"""Reading the section TIFFs, the brain's tilt, the atlas cache and the
validation references.  Everything returns plain numpy plus a metadata dict;
nothing here holds open file handles between calls.
"""
import json
import math

import numpy as np

from section2atlas import config as cfg
from section2atlas import folder as fo


def read_channels(path, channels, mirrored=False):
    """The given channels (array indices, from 0) of one section TIFF at full
    resolution, read in one pass.  A section the CSV marks mirrored is flipped
    left-right here and nowhere else, so s01's working image and s05's native
    pixels are the same view of it."""
    import tifffile
    info = fo.tiff_info(path)
    if info["axes"] == "YX":
        raise ValueError(f"{path}: one channel only, no channels {list(channels)}")
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray().reshape(info["shape"])
    out = []
    for c in channels:
        img = arr[c] if info["axes"] == "CYX" else arr[..., c]
        out.append(img[:, ::-1] if mirrored else img)
    return out


def read_dapi_signal(path, brain, mirrored=False):
    """The DAPI and the signal channel of one section TIFF, in that order
    (cfg.CHANNEL_NAMES).  `brain` is the folder data or the s01 manifest:
    either carries dapi_channel and signal_channel as sections.csv numbers
    them, from 1.  The one place those numbers become array indices."""
    return read_channels(path, (brain["dapi_channel"] - 1,
                                brain["signal_channel"] - 1), mirrored)


def load_tilt(brain):
    """The brain's cutting tilt (rotX, rotY) with its provenance.

    Preferred source: the blind s02t search (its tilt.json); an
    edge-flagged result is refused rather than silently replaced.  Otherwise
    the angles sections.csv carried into the s01 manifest.  A brain with
    neither fails with instructions.  Keys: rotationX_deg/_rad,
    rotationY_deg/_rad and 'tilt_from'."""
    p = cfg.stage_dir(brain, "s02t") / "tilt.json"
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        if t.get("argmax_on_edge"):
            raise RuntimeError(
                f"{p} is edge-flagged (coarse argmax on the grid boundary): "
                f"widen TILT_RANGE_DEG and re-run s02t, or delete tilt.json "
                f"to fall back to the angles in sections.csv")
        return dict(rotationX_deg=t["rotX_deg"], rotationY_deg=t["rotY_deg"],
                    rotationX_rad=t["rotX_rad"], rotationY_rad=t["rotY_rad"],
                    tilt_from="blind s02t tilt search")
    mp = cfg.stage_dir(brain, "s01") / "manifest.json"
    mf = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    if mf.get("rotX_deg") is None:
        raise RuntimeError(
            f"no tilt for {brain!r}: no {p}, and sections.csv gave no "
            f"rotX_deg/rotY_deg -- run `section2atlas stage s02t {brain}` first")
    return dict(rotationX_deg=mf["rotX_deg"], rotationY_deg=mf["rotY_deg"],
                rotationX_rad=math.radians(mf["rotX_deg"]),
                rotationY_rad=math.radians(mf["rotY_deg"]),
                tilt_from="sections.csv (the ABBA angles)")


def block_mean(img, f):
    """Downsample by an integer factor with a block average (antialiased)."""
    h, w = img.shape
    hh, ww = h // f, w // f
    return img[:hh * f, :ww * f].astype(np.float32).reshape(hh, f, ww, f).mean(axis=(1, 3))


def load_atlas(age, kind="reference"):
    """DeMBA volume from the local cache (filled by `section2atlas atlas fetch`)."""
    tag = cfg.ATLASES.get(age)
    if tag is None:
        raise ValueError(f"no atlas for age {age!r}; the pipeline has "
                         f"{sorted(cfg.ATLASES)}")
    p = cfg.ATLAS_CACHE / f"{tag}_{kind}.npy"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing: run `section2atlas atlas fetch`, or point "
            f"S2A_ATLAS_CACHE at the folder that has the atlases")
    return np.load(p)


def validation_dir(brain):
    """This brain's compiled ABBA reference directory (one npz per section,
    keyed by cutting-order index), or None if the brain has none.  Per-brain
    directories make cross-brain mixups structurally impossible; per-section
    gaps INSIDE a directory still surface as missing files at the consumer."""
    if cfg.VALIDATION_PRECOMP_ROOT is None:
        return None
    d = cfg.VALIDATION_PRECOMP_ROOT / brain
    return d if d.is_dir() else None


def load_validation_ref(k, brain):
    """Acquisition-frame DAPI image of section k from the compiled ABBA
    references -- used ONLY to validate the registration, never by the
    pipeline itself.  Returns (image, px_um) with the pixel size from the
    npz's own src_um (it differs per brain), or None if this brain/section
    has no reference."""
    d = validation_dir(brain)
    if d is None:
        return None
    p = d / f"sec{k:02d}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return (np.asarray(z["src_sm"], np.float32),
                float(z["src_um"]) * float(z["sx"]))
