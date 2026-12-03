"""s02 theta_pick: MI's argmax when the rotation profile has contrast, the
dorsal-up prior (0 deg) when it is flat."""
import numpy as np

from section2atlas import config as cfg
from section2atlas.stages import s02_pose_search as s2


def test_peaked_profile_takes_the_argmax():
    peak = int(np.flatnonzero(s2.THETAS == -10.0)[0])
    prof = 0.3 + 0.2 * np.exp(-((s2.THETAS + 10.0) / 15.0) ** 2)
    it, contrast, resolved = s2.theta_pick(prof)
    assert resolved and it == peak
    assert contrast == 1.0 - prof.min() / prof.max() > cfg.THETA_CONTRAST_MIN


def test_flat_profile_with_an_edge_spike_takes_zero():
    # P7_brain1 frame 10: every theta within 11 % of the max, the
    # max a lone sample at the -45 deg window edge
    prof = np.full(len(s2.THETAS), 0.21)
    prof[1::2] = 0.20
    prof[0] = 0.225
    it, contrast, resolved = s2.theta_pick(prof)
    assert not resolved and it == s2.IT0 and s2.THETAS[it] == 0.0
    assert abs(contrast - (1 - 0.20 / 0.225)) < 1e-12


def test_empty_profile_is_unresolved():
    it, contrast, resolved = s2.theta_pick(np.zeros(len(s2.THETAS)))
    assert (it, contrast, resolved) == (s2.IT0, 0.0, False)
