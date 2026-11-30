"""Optional process-level parallelism over energy / k points for the Python engine.

Every energy point of RTA / SpecularAmplitudes is independent (kpar is given per point),
so the points are split into contiguous chunks, solved in worker processes and
concatenated back in order: results are identical to the serial run.
Each worker limits its BLAS to one thread (threadpoolctl), so n_jobs processes do not
oversubscribe the cores. The pool is created once and reused across calls.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_POOL = None
_POOL_SIZE = 0


def _init_worker():
    for var in _THREAD_VARS:
        os.environ[var] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def resolve_n_jobs(n_jobs, points):
    """Number of workers to use (1 means serial). n_jobs < 0 counts back from all cores."""
    if n_jobs is None:
        n_jobs = 1
    n_jobs = int(n_jobs)
    if n_jobs < 0:
        n_jobs = max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    return max(1, min(n_jobs, points))


_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _noop():
    return None


def get_pool(n_workers):
    global _POOL, _POOL_SIZE
    if _POOL is None or _POOL_SIZE != n_workers:
        shutdown()
        # With 'spawn' (macOS, Windows) a worker imports numpy before running the initializer, so
        # the BLAS thread variables must already be in the environment it inherits: set them in
        # the parent while all the workers are started, then restore them.
        saved = {v: os.environ.get(v) for v in _THREAD_VARS}
        os.environ.update({v: '1' for v in _THREAD_VARS})
        try:
            _POOL = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker)
            for f in [_POOL.submit(_noop) for _ in range(n_workers)]:
                f.result()
        finally:
            for v, val in saved.items():
                if val is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = val
        _POOL_SIZE = n_workers
    return _POOL


def shutdown():
    """Terminate the shared worker pool (it is otherwise kept alive for reuse)."""
    global _POOL, _POOL_SIZE
    if _POOL is not None:
        _POOL.shutdown()
    _POOL = None
    _POOL_SIZE = 0


def run_chunked(func, n_workers, points, args, merge):
    """func(*args, idx) on contiguous chunks of range(points); merge(list of results)."""
    chunks = [c for c in np.array_split(np.arange(points), n_workers) if len(c)]
    pool = get_pool(n_workers)
    futures = [pool.submit(func, *args, idx) for idx in chunks]
    return merge([fut.result() for fut in futures])
