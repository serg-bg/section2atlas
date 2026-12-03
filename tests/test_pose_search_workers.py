"""The pose-search workers under the spawn start method, on synthetic data.

Two tiny sections and three fake atlas planes go through Searcher (spawn
pool plus shared memory) and through surface() in this process; the two
must agree exactly.  Spawn is the only path Windows and macOS have."""
import numpy as np
import pytest

from section2atlas import config as cfg
from section2atlas.core import canvas as cv
from section2atlas.stages import s02_pose_search as s2

H, W = cfg.CANVAS_HW


def _section(h, w, cy, cx, ry, rx, seed):
    yy, xx = np.mgrid[:h, :w]
    noise = 1 + 0.3 * np.random.default_rng(seed).random((h, w))
    img = np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)) * noise
    mask = img > 0.2
    return (img * mask).astype(np.float32), mask


@pytest.fixture(scope="module")
def data():
    imgs, masks = zip(_section(120, 150, 60, 75, 40, 55, 0),
                      _section(120, 150, 55, 80, 35, 60, 1))
    sec = s2.Sections(np.stack(imgs), np.stack(masks),
                      [[75, 60], [80, 55]], cfg.CANVAS_UM)
    rng = np.random.default_rng(2)
    planes = s2.Planes.empty(3)
    for iz in range(3):
        m = np.zeros((H, W), bool)
        m[150 + 10 * iz:300, 200:450 + 20 * iz] = True
        planes.pidx[iz] = (rng.integers(0, cfg.MI_BINS, H * W)
                           * m.ravel()).astype(np.uint8)
        planes.pok[iz] = iz != 1
        planes.pmq[iz] = np.fft.rfft2(cv.quarter(m))
    return sec, planes


def test_spawn_workers_match_in_process(data):
    sec, planes = data
    with s2.Searcher(sec, planes.nz, workers=2) as srch:
        for k, v in planes.arrays().items():
            getattr(srch.planes, k)[...] = v
        srch.publish_planes()
        S, T = srch.surfaces()
        Sq, Tq = srch.surfaces(quiet=True)
    assert S.shape == (sec.n, planes.nz, len(s2.THETAS))
    for i in range(sec.n):
        _, s_i, t_i = s2.surface(sec, planes, i)
        assert np.array_equal(S[i], s_i)
        assert np.array_equal(T[i], t_i)
    assert np.array_equal(S, Sq) and np.array_equal(T, Tq)
    assert S[:, 1].max() == 0.0          # a plane with pok False scores 0
    assert S[:, [0, 2]].max() > 0.0
