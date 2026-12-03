"""The DeMBA atlas volumes: fetched from BrainGlobe's store, converted to
.npy, verified against the digests of the volumes the pipeline was
validated with.

Three ages at 25 um, orientation 'asr', shape (564, 320, 456).  Each
BrainGlobe tarball (about 390 MB) holds reference.tiff (uint16) and
annotation.tiff (uint32) plus other references the pipeline never reads.
Only those two are kept, as <tag>_reference.npy and <tag>_annotation.npy in
the cache directory.  A fetch whose result does not match the digests
fails and keeps nothing.
"""
import hashlib
import io
import os
import tarfile
import time
import urllib.request

import numpy as np
import tifffile

from section2atlas import config as cfg

NAMES = {"P7": "demba_allen_seg_dev_mouse_p7_25um",
         "P14": "demba_allen_seg_dev_mouse_p14_25um",
         "P21": "demba_allen_seg_dev_mouse_p21_25um"}
VERSION = "1.0"
URL = "https://gin.g-node.org/BrainGlobe/atlases/raw/master/{name}_v{version}.tar.gz"
KINDS = ("reference", "annotation")
SHAPE = (564, 320, 456)
# sha256 of the raw array bytes (BrainGlobe v1.0 tarballs, converted 2026-08
# and checked bit-exact against the tiffs on 2026-10-19)
DIGESTS = {
    ("p7", "reference"): "6b7329457069743c44c18efd8ea2541813c7bac7a49438cda8f7cc67852371b3",
    ("p7", "annotation"): "5b4affd5eb2523952287cb7fd484032b7af00bbb1faa54f193b200b0915e468b",
    ("p14", "reference"): "c2c9ea7eb3e8fc2e3fd16fed5c872bf94acb8cad25ad114665b14a0834b0ecd3",
    ("p14", "annotation"): "1ef0f539d0967e1a486d90e9f8bec1a4aa1b5ec7b9eb5eb36a2c6caa438b68f2",
    ("p21", "reference"): "4ed33a54a0a89acccc2403274278e5820f53f395e8bbc3f4da2d62bbf77d3793",
    ("p21", "annotation"): "1f9dcf8dd88fbcf87cdba076c8f14e3884ee90c747961b5a745d6d3c582094f0",
}


def path(age, kind, cache=None):
    return (cache or cfg.ATLAS_CACHE) / f"{cfg.ATLASES[age]}_{kind}.npy"


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def check(age, cache=None):
    """Problems with this age's cached volumes; an empty list means both are
    present and are the validated volumes (about 1 s per age to hash)."""
    problems = []
    for kind in KINDS:
        p = path(age, kind, cache)
        if not p.exists():
            problems.append(f"{p.name} missing")
            continue
        a = np.load(p, mmap_mode="r")
        if a.shape != SHAPE:
            problems.append(f"{p.name}: shape {a.shape}, expected {SHAPE}")
        elif digest(a) != DIGESTS[(cfg.ATLASES[age], kind)]:
            problems.append(f"{p.name}: not the validated volume (digest differs)")
    return problems


def _save(dest, arr):
    part = dest.with_name(dest.name + ".part")
    try:
        with open(part, "wb") as f:
            np.save(f, arr)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def download(url, dest, log=print):
    """Stream `url` to `dest` (via dest.part, so a partial file never carries
    the final name), printing progress every tenth."""
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done, mark, t0 = 0, 0, time.time()
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and done * 10 // total > mark:
                    mark = done * 10 // total
                    log(f"    {done / 1e6:.0f} / {total / 1e6:.0f} MB "
                        f"({time.time() - t0:.0f} s)")
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def convert(source, targets, log=print):
    """Save reference.tiff and annotation.tiff from `source` (a BrainGlobe
    tarball, or a folder such as ~/.brainglobe/<name>_v1.0) as the .npy files
    in `targets` (kind -> path).  Nothing else leaves the tarball."""
    if source.is_dir():
        for kind, dest in targets.items():
            log(f"    converting {source / f'{kind}.tiff'}")
            _save(dest, tifffile.imread(source / f"{kind}.tiff"))
        return
    found = set()
    with tarfile.open(source, "r:gz") as tar:
        for m in tar:
            kind = os.path.basename(m.name).removesuffix(".tiff")
            if kind not in targets or not m.isfile():
                continue
            log(f"    converting {m.name} ({m.size / 1e6:.0f} MB)")
            with tar.extractfile(m) as f:
                _save(targets[kind], tifffile.imread(io.BytesIO(f.read())))
            found.add(kind)
    missing = set(targets) - found
    if missing:
        raise RuntimeError(f"{source} has no {', '.join(sorted(missing))}.tiff")


def fetch(age, cache=None, force=False, source=None, log=print):
    """Make this age's volumes present and verified in the cache.  Downloads
    the BrainGlobe tarball unless `source` names a local tarball or an
    extracted BrainGlobe folder."""
    cache = cache or cfg.ATLAS_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    targets = {k: path(age, k, cache) for k in KINDS}
    if not force and not check(age, cache):
        log(f"  {age}: already in {cache}, verified")
        return
    if source is None:
        url = URL.format(name=NAMES[age], version=VERSION)
        tarball = cache / url.rsplit("/", 1)[1]
        log(f"  {age}: downloading {url}")
        download(url, tarball, log)
        try:
            convert(tarball, targets, log)
        finally:
            tarball.unlink()
    else:
        convert(source, targets, log)
    problems = check(age, cache)
    if problems:
        for p in targets.values():
            p.unlink(missing_ok=True)
        raise RuntimeError(f"{age}: the converted volumes are not the "
                           f"validated ones ({'; '.join(problems)}); "
                           f"nothing was kept")
    log(f"  {age}: ok, {cache}")
