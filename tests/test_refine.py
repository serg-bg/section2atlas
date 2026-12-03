"""s03 footprint_growth: the pose mask pushed through a deformation field."""
import numpy as np

from section2atlas.stages import s03_refine as s03


def _square(h=120, w=160, side=20):
    m = np.zeros((h, w), bool)
    m[h // 2 - side // 2:h // 2 + side // 2, w // 2 - side // 2:w // 2 + side // 2] = True
    return m


def test_identity_field_keeps_the_footprint():
    m = _square()
    assert s03.footprint_growth(m, np.zeros(m.shape + (2,), np.float32)) == 1.0


def test_zoom_field_scales_the_footprint():
    # registered(x) = moving(c + (x - c) / s): every fixed pixel within s times
    # the square's half-side of the centre samples tissue -> area grows s^2
    m = _square()
    rr, cc = np.indices(m.shape, dtype=np.float32)
    cy, cx = (m.shape[0] - 1) / 2, (m.shape[1] - 1) / 2
    s = 2.0
    field = np.stack([(cx - cc) * (1 - 1 / s), (cy - rr) * (1 - 1 / s)], axis=-1)
    g = s03.footprint_growth(m, field)
    assert abs(g - s ** 2) < 0.15
    # shrinking the section (s < 1) must read below one, not be clipped at it
    s = 0.5
    field = np.stack([(cx - cc) * (1 - 1 / s), (cy - rr) * (1 - 1 / s)], axis=-1)
    assert abs(s03.footprint_growth(m, field) - s ** 2) < 0.05
