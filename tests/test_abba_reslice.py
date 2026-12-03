"""The two ABBA z numbers: the on-screen Z and the stored slicingAxisPosition."""
import pytest

from section2atlas import abba_reslice as ar
from section2atlas import atlas


def test_margin_is_15_percent_of_half_the_ap_extent():
    assert ar.abba_z_margin_mm(atlas.SHAPE) == pytest.approx(1.0575)
    # P7_brain1, one section: canvas "Z: 05.358 mm", state file 6.41554
    assert 5.358 + ar.abba_z_margin_mm(atlas.SHAPE) == pytest.approx(6.4155, abs=5e-4)


def test_on_screen_z_is_the_atlas_ap_coordinate_within_a_voxel():
    ap = ar.abba_z_to_demba_ap_mm(ar.abba_z_margin_mm(atlas.SHAPE), atlas.SHAPE)
    assert abs(ap) < ar.ATLAS_RES_MM
