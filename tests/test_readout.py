"""s05's label index: fixed by the Allen structure graph, 16-bit safe."""
import numpy as np
import pytest

from section2atlas.stages import s05_readout as s05


def test_label_index_is_zero_then_the_graph_ids_ascending():
    struct = {672: {"acronym": "CP"}, 1: {"acronym": "TMv"},
              614454277: {"acronym": "x"}}
    ids = s05.label_index(struct)
    assert ids.tolist() == [0, 1, 672, 614454277]
    assert int(np.searchsorted(ids, 672)) == 2        # CP's pixel value


def test_label_index_refuses_more_regions_than_16_bits():
    with pytest.raises(RuntimeError):
        s05.label_index(dict.fromkeys(range(1, 65536)))
