from pathlib import Path

import numpy as np
from mpi4py import MPI


def layout(length, size):
    block, extra = divmod(length, size)
    ranks = np.arange(size, dtype=np.int64)
    return block + (ranks < extra), ranks * block + np.minimum(ranks, extra)


def read_problem(directory):
    directory = Path(directory)
    n, m = map(int, (directory / "in.dat").read_text().split())
    if min(m, n) < 1:
        raise ValueError("Expected positive dimensions")
    a = np.loadtxt(directory / "AData.dat").reshape(m, n)
    b = np.loadtxt(directory / "bData.dat").reshape(m)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Inputs must be finite")
    return a, b


def read_root(comm, directory):
    a = b = error = None
    if comm.rank == 0:
        try:
            a, b = read_problem(directory)
        except (OSError, ValueError) as exc:
            error = str(exc)
    error = comm.bcast(error)
    if error:
        raise SystemExit(error)
    return a, b


def scatter_rows(comm, a, b):
    root = comm.rank == 0
    m, n = comm.bcast(a.shape if root else None)
    counts, offsets = layout(m, comm.size)
    local_a = np.empty((counts[comm.rank], n))
    local_b = np.empty(counts[comm.rank])
    source_a = [a, counts * n, offsets * n, MPI.DOUBLE] if root else None
    source_b = [b, counts, offsets, MPI.DOUBLE] if root else None
    comm.Scatterv(source_a, local_a)
    comm.Scatterv(source_b, local_b)
    return local_a, local_b


def reference(a, b, alpha):
    if alpha:
        n = a.shape[1]
        a = np.vstack((a, np.sqrt(alpha) * np.eye(n)))
        b = np.concatenate((b, np.zeros(n)))
    return np.linalg.lstsq(a, b, rcond=None)[0]
