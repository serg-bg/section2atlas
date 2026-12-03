"""ingest_mask on synthetic frames shaped like the real failures (2026-10-24)."""
import numpy as np

from section2atlas.core import scoring as sc


def ellipse(shape, cy, cx, ry, rx):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1


def test_dim_half_of_the_section_is_kept():
    # P7_brain1: flat background 107, ventral tissue ~125, dorsal ~160
    rng = np.random.default_rng(0)
    shape = (300, 400)
    tissue = ellipse(shape, 150, 200, 110, 160)
    dorsal = tissue & (np.arange(300)[:, None] < 150)
    x = 107 + rng.normal(0, 1.0, shape)
    x[tissue] = 128 + rng.normal(0, 3.0, tissue.sum())
    x[dorsal] = 160 + rng.normal(0, 6.0, dorsal.sum())
    m = sc.ingest_mask(x.astype(np.float32))
    assert (m & tissue).sum() > 0.97 * tissue.sum()        # the dim half too
    assert (m & ~tissue).sum() < 0.02 * tissue.sum()       # and not the background


def test_bright_tile_rectangle_is_not_tissue():
    # three levels: black canvas, bright tile rectangle, tissue barely above it
    rng = np.random.default_rng(1)
    shape = (300, 400)
    x = np.zeros(shape)
    tile = np.zeros(shape, bool)
    tile[30:270, 40:360] = True
    x[tile] = 150 + rng.normal(0, 2.0, tile.sum())
    tissue = ellipse(shape, 150, 200, 90, 130)
    x[tissue] = 200 + rng.normal(0, 8.0, tissue.sum())
    m = sc.ingest_mask(x.astype(np.float32))
    assert (m & tissue).sum() > 0.97 * tissue.sum()
    assert (m & tile & ~tissue).sum() < 0.02 * tissue.sum()


def test_blank_frame():
    assert not sc.ingest_mask(np.zeros((50, 50), np.float32)).any()
