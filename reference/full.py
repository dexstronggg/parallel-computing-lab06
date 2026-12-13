"""Program 3-1: each rank owns a slice of each N-vector."""

import numpy as np
from mpi4py import MPI

from .problem import layout


class Full:
    def __init__(self, comm, n):
        self.comm = comm
        self.n = n
        self.counts, self.offsets = layout(n, comm.size)

    def empty_block(self):
        return np.empty(self.counts[self.comm.rank])

    def initial_x(self):
        x = self.empty_block()
        source = None
        if self.comm.rank == 0:
            source = [np.zeros(self.n), self.counts, self.offsets, MPI.DOUBLE]
        self.comm.Scatterv(source, x)
        return x

    def expand(self, block):
        full = np.empty(self.n)
        self.comm.Allgatherv(block, [full, self.counts, self.offsets,
                                     MPI.DOUBLE])
        return full

    def sum_contributions(self, partial):
        block = self.empty_block()
        self.comm.Reduce_scatter(partial, block, self.counts, op=MPI.SUM)
        return block

    def dot(self, x, y):
        total = np.empty(())
        self.comm.Allreduce(np.array(x @ y), total, op=MPI.SUM)
        return float(total)

    def collect(self, x):
        result = target = None
        if self.comm.rank == 0:
            result = np.empty(self.n)
            target = [result, self.counts, self.offsets, MPI.DOUBLE]
        self.comm.Gatherv(x, target)
        return result
