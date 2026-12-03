"""core/shared.py round trip through a spawn-started worker."""
import multiprocessing as mp

import numpy as np
import pytest

from section2atlas.core import shared


def _read(ref):
    with shared.attached(ref) as a:
        return _summarise(a)


def _summarise(a):
    return {k: (v.shape, v.dtype.str, float(v.sum())) for k, v in a.items()}


def test_worker_sees_owner_arrays_and_updates():
    imgs = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    flags = np.array([True, False, True])
    shm = shared.Shared(dict(imgs=imgs, flags=flags))
    try:
        with mp.get_context("spawn").Pool(1) as pool:
            assert pool.apply(_read, (shm.ref,)) == _summarise(
                dict(imgs=imgs, flags=flags))
            shm.put("imgs", imgs * 2)
            assert pool.apply(_read, (shm.ref,))["imgs"][2] == 2 * imgs.sum()
            with pytest.raises(ValueError):
                shm.put("imgs", imgs[0])
            pool.close()
            pool.join()
    finally:
        shm.close()
    name = shm.ref["imgs"][0]
    with pytest.raises(FileNotFoundError):
        mp.shared_memory.SharedMemory(name=name)
