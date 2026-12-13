import numpy as np
from mpi4py import MPI

from .grid import product


def dot(row, u, v):
    total = np.empty(())
    row.Allreduce(np.array(u @ v), total, op=MPI.SUM)
    return total.item()


def conjugate_gradient_method(grid, b, comm_row, comm_col, epsilon, alpha=0.0):
    a = grid.block
    top = comm_col.rank == 0
    left = comm_row.rank == 0
    x = np.zeros(grid.width) if top else None
    status = np.zeros(1, dtype=np.int32)
    steps = 0
    grid.comm.Barrier()
    start = MPI.Wtime()
    ax = product(a, x, comm_row, comm_col)
    residual = b - ax if left else None
    r = product(a.T, residual, comm_col, comm_row)
    if top:
        rho = dot(comm_row, r, r)
        p = r.copy()
        status[0] = 1 if np.sqrt(rho) <= epsilon else 0
        if not np.isfinite(rho):
            status[0] = -1
    else:
        p = None
    comm_col.Bcast(status)
    while not status[0] and steps < grid.n:
        ap = product(a, p, comm_row, comm_col)
        q = product(a.T, ap, comm_col, comm_row)
        if top:
            q += alpha * p
            curvature = dot(comm_row, p, q)
            if curvature <= 0 or not np.isfinite(curvature):
                status[0] = -1
            else:
                step = rho / curvature
                x += step * p
                r -= step * q
                new = dot(comm_row, r, r)
                if not np.isfinite(new):
                    status[0] = -1
                elif np.sqrt(new) <= epsilon:
                    status[0] = 1
                elif steps + 1 < grid.n:
                    p = r + (new / rho) * p
                    rho = new
        steps += 1
        comm_col.Bcast(status)
    elapsed = MPI.Wtime() - start
    if status[0] < 0:
        raise ArithmeticError("Invalid CG curvature or residual")
    seconds = grid.comm.reduce(elapsed, op=MPI.MAX)
    return grid.gather(x, columns=True), seconds, steps
