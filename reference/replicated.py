"""Program 3-2: all ranks keep complete N-vectors."""

import numpy as np
from mpi4py import MPI


class Replicated:
    def __init__(self, comm, n):
        self.comm = comm
        self.n = n

    def initial_x(self):
        return np.zeros(self.n)

    def expand(self, x):
        return x

    def sum_contributions(self, partial):
        result = np.empty_like(partial)
        self.comm.Allreduce(partial, result, op=MPI.SUM)
        return result

    def dot(self, x, y):
        return float(x @ y)

    def collect(self, x):
        return x if self.comm.rank == 0 else None
