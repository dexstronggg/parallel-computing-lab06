from math import isqrt

import numpy as np
from mpi4py import MPI


def create_cart(comm):
    k = isqrt(comm.size)
    if k * k != comm.size:
        if comm.rank == 0:
            print("Process count must be a perfect square (1, 4, 9, 16, ...)")
        raise SystemExit(2)
    return comm.Create_cart(dims=(k, k), periods=(True, True), reorder=True)


def circulate(cart, value, axis, neighbours):
    source, dest = neighbours
    k = cart.dims[axis]
    index = cart.coords[axis]
    packet = np.ascontiguousarray(value).copy()
    parts = np.empty((k, packet.size), dtype=packet.dtype)
    parts[index] = packet
    for step in range(1, k):
        cart.Sendrecv_replace(packet, dest=dest, source=source,
                              sendtag=axis, recvtag=axis)
        parts[(index - step) % k] = packet
    return parts


def ring_sum(cart, value, axis, neighbours):
    return circulate(cart, value, axis, neighbours).sum(axis=0)


class Blocks:
    def __init__(self, comm, cart, a, b):
        self.cart = cart
        self.root = comm.bcast(cart.Get_rank() if comm.rank == 0 else None)
        self.m, self.n = cart.bcast(a.shape if cart.rank == self.root else None,
                                    root=self.root)
        k = cart.dims[0]
        self.h = (self.m + k - 1) // k
        self.w = (self.n + k - 1) // k
        i, j = cart.coords
        self.rows = slice(i*self.h, (i+1)*self.h)
        self.cols = slice(j*self.w, (j+1)*self.w)
        self.a = np.empty((self.h, self.w))
        self.b = np.empty(self.h)
        matrix = rhs = None
        if cart.rank == self.root:
            padded = np.zeros((k*self.h, k*self.w))
            padded[:self.m, :self.n] = a
            matrix = np.ascontiguousarray(
                padded.reshape(k, self.h, k, self.w).transpose(0, 2, 1, 3))
            rhs = np.repeat(np.pad(b, (0, k*self.h-self.m)).reshape(k, self.h),
                            k, axis=0)
        cart.Scatter(matrix, self.a, root=self.root)
        cart.Scatter(rhs, self.b, root=self.root)


def multiply(cart, block, vector, axis, neighbours):
    partial = block @ vector
    piece = ring_sum(cart, partial, axis, neighbours[axis])
    return circulate(cart, piece, 1-axis, neighbours[1-axis]).ravel()


def dot(cart, x, y, horizontal):
    return ring_sum(cart, np.array([x @ y]), 1, horizontal).item()


def conjugate_gradient_method(data, comm_cart, epsilon):
    neighbour_up, neighbour_down = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)
    neighbours = ((neighbour_up, neighbour_down),
                  (neighbour_left, neighbour_right))
    a = data.a
    x = np.zeros(data.w)
    steps = 0
    comm_cart.Barrier()
    start = MPI.Wtime()
    ax = multiply(comm_cart, a, x, 1, neighbours)
    residual = data.b - ax[data.rows]
    r = multiply(comm_cart, a.T, residual, 0, neighbours)[data.cols].copy()
    p = r.copy()
    rho = dot(comm_cart, r, r, neighbours[1])
    while steps < data.n:
        if not np.isfinite(rho):
            raise ArithmeticError("Nonfinite residual")
        if np.sqrt(rho) <= epsilon:
            break
        ap = multiply(comm_cart, a, p, 1, neighbours)
        q = multiply(comm_cart, a.T, ap[data.rows], 0, neighbours)[data.cols]
        curvature = dot(comm_cart, p, q, neighbours[1])
        if curvature <= 0 or not np.isfinite(curvature):
            raise ArithmeticError("Invalid CG curvature")
        step = rho / curvature
        x += step * p
        r -= step * q
        new = dot(comm_cart, r, r, neighbours[1])
        steps += 1
        if not np.isfinite(new):
            raise ArithmeticError("Nonfinite residual")
        if np.sqrt(new) <= epsilon or steps == data.n:
            break
        p = r + (new / rho) * p
        rho = new
    elapsed = MPI.Wtime() - start
    times = comm_cart.gather(elapsed, root=data.root)
    answer = circulate(data.cart, x, 1, neighbours[1]).ravel()[:data.n]
    return answer, max(times) if times else None, steps
