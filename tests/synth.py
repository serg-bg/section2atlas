"""Helpers that build tiny spec-conformant animal folders for the tests."""
import csv

import numpy as np
import tifffile

from section2atlas import folder as fo


def write_tiff(path, n_channels=2, dtype=np.uint16, px_um=0.5, shape=(8, 10),
               blob=False):
    """A small ImageJ-style TIFF.  `blob` puts a bright disc on a dim
    background so the tissue mask finds something."""
    rng = np.random.default_rng(abs(hash(path.name)) % 1000)
    if blob:
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        disc = (yy - shape[0] / 2) ** 2 + (xx - shape[1] / 2) ** 2 < (shape[0] / 3) ** 2
        arr = np.where(disc, 3000, 100) + rng.integers(0, 50, shape)
        arr = np.stack([arr] * n_channels).astype(dtype)
    else:
        arr = rng.integers(0, 4000, (n_channels, *shape)).astype(dtype)
    if px_um is None:        # plain TIFF: no ImageJ unit, no ResolutionUnit
        tifffile.imwrite(path, arr, metadata={"axes": "CYX"})
    else:
        tifffile.imwrite(path, arr, imagej=True, resolution=(1 / px_um, 1 / px_um),
                         metadata={"unit": "micron", "axes": "CYX"})
    return arr


def write_csv(folder, rows, animal=None, age="P14", header=fo.COLUMNS, bom=False,
              channels=None):
    """rows: (file, order, z_mm, z_frame, rotX, rotY, mirrored, notes).
    `channels` adds the optional columns, e.g. {"dapi_channel": "3"}: one
    value for every row, or a list with one per row."""
    animal = animal or folder.name
    channels = channels or {}
    with open(folder / "sections.csv", "w", newline="",
              encoding="utf-8-sig" if bom else "utf-8") as f:
        w = csv.writer(f)
        w.writerow([*header, *channels])
        for i, (file, order, z, zf, rx, ry, m, notes) in enumerate(rows):
            w.writerow([file, animal, age, order, z, zf, rx, ry, m, notes]
                       + [v[i] if isinstance(v, list) else v
                          for v in channels.values()])


def make_folder(parent, name="A", rows=None, **tiff_kw):
    rows = rows if rows is not None else [
        (f"{name}_s01.tif", 1, "5.0", "abba", "-10", "1", "no", ""),
        (f"{name}_s02.tif", 2, "5.6", "abba", "-10", "1", "yes", "flipped"),
        (f"{name}_s03.tif", 3, "6.1", "abba", "-10", "1", "", ""),
    ]
    folder = parent / name
    folder.mkdir()
    for r in rows:
        write_tiff(folder / r[0], **tiff_kw)
    write_csv(folder, rows)
    return folder
