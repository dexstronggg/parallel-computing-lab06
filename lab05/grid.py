from math import isqrt

import numpy as np
from mpi4py import MPI


def auxiliary_arrays_determination(M, num):
    base, extra = divmod(M, num)
    ranks = np.arange(num, dtype=np.int64)
    return base + (ranks < extra), base * ranks + np.minimum(ranks, extra)


def grid_size(comm):
    k = isqrt(comm.size)
    if k * k != comm.size:
        if comm.rank == 0:
            print("Process count must be a perfect square (1, 4, 9, 16, ...)")
        raise SystemExit(2)
    return k


def split_size(counts, axis, other):
    size = np.empty(1, dtype=np.int64)
    if other.rank == 0:
        axis.Scatter(counts, size)
    other.Bcast(size)
    return int(size[0])


class Grid:
    def __init__(self, comm, a):
        self.comm = comm
        self.k = k = grid_size(comm)
        i, j = divmod(comm.rank, k)
        self.row = comm.Split(i, comm.rank)
        self.col = comm.Split(j, comm.rank)
        assert (self.row.rank, self.col.rank) == (j, i)
        dims = np.empty(2, dtype=np.int64)
        self.mc = self.md = self.nc = self.nd = None
        if comm.rank == 0:
            dims[:] = a.shape
            self.mc, self.md = auxiliary_arrays_determination(dims[0], k)
            self.nc, self.nd = auxiliary_arrays_determination(dims[1], k)
        comm.Bcast(dims)
        self.m, self.n = map(int, dims)
        self.width = split_size(self.nc, self.row, self.col)
        self.height = split_size(self.mc, self.col, self.row)
        self.block = np.empty((self.height, self.width))
        self.distribute(a)

    def packed_strip(self, a, i):
        if self.comm.rank:
            return None
        h = self.mc[i]
        strip = a[self.md[i]:self.md[i] + h]
        data = np.concatenate([strip[:, d:d + w].ravel()
                               for d, w in zip(self.nd, self.nc)])
        counts, offsets = h * self.nc, h * self.nd
        if i:
            counts = np.insert(counts, 0, 0)
            offsets = np.insert(offsets, 0, 0)
        return [data, counts, offsets, MPI.DOUBLE]

    def distribute(self, a):
        if self.col.rank == 0:
            self.row.Scatterv(self.packed_strip(a, 0), self.block)
        group = self.comm.Get_group()
        for i in range(1, self.k):
            first = i * self.k
            temp = group.Range_incl([(0, 0, 1), (first, first+self.k-1, 1)])
            channel = self.comm.Create(temp)
            temp.Free()
            if channel != MPI.COMM_NULL:
                target = self.block if self.comm.rank else np.empty(0)
                channel.Scatterv(self.packed_strip(a, i), target)
                channel.Free()
        group.Free()

    def scatter(self, vector, *, columns):
        axis, other = (self.row, self.col) if columns else (self.col, self.row)
        if other.rank:
            return None
        counts, offsets = (self.nc, self.nd) if columns else (self.mc, self.md)
        source = [vector, counts, offsets, MPI.DOUBLE] if not axis.rank else None
        part = np.empty(self.width if columns else self.height)
        axis.Scatterv(source, part)
        return part

    def gather(self, part, *, columns):
        axis, other = (self.row, self.col) if columns else (self.col, self.row)
        if other.rank:
            return None
        result = target = None
        if axis.rank == 0:
            counts, offsets = (self.nc, self.nd) if columns else (self.mc, self.md)
            result = np.empty(self.n if columns else self.m)
            target = [result, counts, offsets, MPI.DOUBLE]
        axis.Gatherv(part, target)
        return result

    def close(self):
        self.row.Free()
        self.col.Free()


def product(block, part, row, col):
    x = part if col.rank == 0 else np.empty(block.shape[1])
    col.Bcast(x)
    result = np.empty(block.shape[0]) if row.rank == 0 else None
    row.Reduce(np.dot(block, x), result, op=MPI.SUM)
    return result
