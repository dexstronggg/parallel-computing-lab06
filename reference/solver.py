"""Conjugate gradients for the normal equations, without forming A.T @ A."""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI

from .full import Full
from .replicated import Replicated

VERSIONS = {"full": Full, "replicated": Replicated}


@dataclass
class Result:
    x: object
    steps: int
    residual: float
    seconds: float


def solve(comm, local_a, local_b, version, alpha=0.0, epsilon=0.0,
          max_steps=None):
    n = local_a.shape[1]
    limit = n if max_steps is None else max_steps
    if (not np.isfinite([alpha, epsilon]).all()
            or min(alpha, epsilon) < 0 or limit < 1):
        raise ValueError("Expected finite nonnegative alpha/epsilon and a "
                         "positive iteration limit")
    vectors = VERSIONS[version](comm, n)
    x = vectors.initial_x()
    steps = 0
    comm.Barrier()
    start = MPI.Wtime()
    for i in range(limit):
        if i == 0:
            data_residual = local_b - local_a @ vectors.expand(x)
            r = vectors.sum_contributions(local_a.T @ data_residual) - alpha*x
            rho = vectors.dot(r, r)
            p = r.copy()
            if rho == 0 or np.sqrt(rho) <= epsilon:
                break
        full_p = vectors.expand(p)
        q = vectors.sum_contributions(local_a.T @ (local_a @ full_p))
        q += alpha * p
        curvature = vectors.dot(p, q)
        if not np.isfinite(curvature) or curvature <= 0:
            raise ArithmeticError("Nonpositive or nonfinite CG curvature")
        step = rho / curvature
        x += step * p
        r -= step * q
        steps += 1
        new_rho = vectors.dot(r, r)
        if not np.isfinite(new_rho):
            raise ArithmeticError("Nonfinite CG residual")
        if new_rho == 0 or np.sqrt(new_rho) <= epsilon or steps == limit:
            rho = new_rho
            break
        p = r + (new_rho / rho) * p
        rho = new_rho
    elapsed = MPI.Wtime() - start
    seconds = comm.reduce(elapsed, op=MPI.MAX, root=0)
    return Result(vectors.collect(x), steps, np.sqrt(rho), seconds)
