"""Shared-memory copies of numpy arrays for spawn-started worker processes.

Workers started with the "spawn" method (the only one Windows has, and the
default on macOS) begin as empty processes, so anything they read must be
handed to them explicitly.  Pickling tens of megabytes into every task is
too slow for the tilt search, so the arrays go into shared memory once:

    shm = Shared(dict(imgs=imgs, planes=planes))   # owner: copy in
    pool.starmap(task, [(i, shm.ref) for i in ...])  # ref is small, picklable
    shm.put("planes", new_planes)                   # overwrite in place
    shm.close()                                     # owner, when done

and inside the task:

    with attached(ref) as a:                        # a["imgs"] is a view
        return work(a)                              # keep views in a callee
"""
import contextlib
from multiprocessing import shared_memory

import numpy as np


class Shared:
    """The owning process's handle on a set of named shared-memory arrays."""

    def __init__(self, arrays):
        self.blocks, self.ref = {}, {}
        for k, a in arrays.items():
            a = np.ascontiguousarray(a)
            blk = shared_memory.SharedMemory(create=True, size=max(a.nbytes, 1))
            self.blocks[k] = blk
            self.ref[k] = (blk.name, a.shape, a.dtype.str)
            self.put(k, a)

    def put(self, k, a):
        """Overwrite array `k` in place; shape and dtype must match."""
        name, shape, dt = self.ref[k]
        a = np.asarray(a)
        if a.shape != shape or a.dtype.str != dt:
            raise ValueError(f"{k}: {a.shape} {a.dtype} does not match the "
                             f"shared block {shape} {dt}")
        np.ndarray(shape, dt, buffer=self.blocks[k].buf)[...] = a

    def close(self):
        """Release and unlink every block.  Call once the workers are done."""
        for blk in self.blocks.values():
            blk.close()
            blk.unlink()
        self.blocks = {}


@contextlib.contextmanager
def attached(ref):
    """Worker side: the arrays behind `ref`, as views into shared memory.

    Every view must be gone when the block ends, so build them in a callee's
    frame rather than in locals of the function that holds this context."""
    blocks = {k: shared_memory.SharedMemory(name=name)
              for k, (name, _, _) in ref.items()}
    arrays = {k: np.ndarray(shape, dt, buffer=blocks[k].buf)
              for k, (_, shape, dt) in ref.items()}
    try:
        yield arrays
    finally:
        arrays.clear()
        for blk in blocks.values():
            try:
                blk.close()
            except BufferError:
                # a view is still alive, which happens when an exception is
                # propagating with the frame that holds it; the OS frees the
                # mapping when the worker exits, and the owner unlinks it
                pass
