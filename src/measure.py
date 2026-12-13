import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from lab05.cg import conjugate_gradient_method as solve_grid
from lab05.grid import Grid
from reference.problem import scatter_rows
from reference.solver import solve
from .torus import Blocks, conjugate_gradient_method, create_cart

CASES = {"A": (20000, 200, 4101), "B": (8000, 500, 4102),
         "C": (2000, 1000, 4103)}
METHODS = ["3-1", "3-2", "2D", "Torus"]


class Profile:
    def __init__(self, comm, counter):
        self.comm = comm
        self.counter = counter

    def __getattr__(self, name):
        method = getattr(self.comm, name)
        if name not in ("Bcast", "Reduce", "Allreduce", "Allgatherv",
                        "Reduce_scatter", "Sendrecv_replace"):
            return method

        def timed(*args, **kwargs):
            start = MPI.Wtime()
            result = method(*args, **kwargs)
            self.counter[0] += MPI.Wtime() - start
            self.counter[1] += 1
            return result
        return timed


def run(comm, cart, case, m, n, seed, rows):
    a = b = x = eps = None
    if comm.rank == 0:
        rng = np.random.default_rng(seed)
        a = rng.integers(-5, 6, (m, n), dtype=np.int8).astype(np.float64)
        x = np.random.default_rng(seed + 100).normal(size=n)
        b = a @ x
        eps = 1e-8 * np.linalg.norm(a.T @ b)
    eps = comm.bcast(eps)
    local_a, local_b = scatter_rows(comm, a, b)
    g = Grid(comm, a)
    part = g.scatter(b, columns=False)
    data = Blocks(comm, cart, a, b)
    try:
        for trial in range(9):
            shift = trial % len(METHODS)
            for method in METHODS[shift:] + METHODS[:shift]:
                counter = [0., 0]

                def wrap(channel):
                    return Profile(channel, counter) if trial > 5 else channel

                if method == "Torus":
                    answer, seconds, steps = conjugate_gradient_method(
                        data, wrap(cart), eps)
                elif method == "2D":
                    answer, seconds, steps = solve_grid(
                        g, part, wrap(g.row), wrap(g.col), eps)
                else:
                    version = "full" if method == "3-1" else "replicated"
                    result = solve(wrap(comm), local_a, local_b, version,
                                   epsilon=eps)
                    answer, seconds, steps = result.x, result.seconds, result.steps
                if trial > 5:
                    counters = comm.gather(counter)
                ok = None
                if comm.rank == 0:
                    error = np.linalg.norm(answer - x) / np.linalg.norm(x)
                    ok = bool(error < 1e-6 and 0 < steps <= n)
                    if 1 <= trial <= 5:
                        rows.append((case, m, n, comm.size, method, "solve",
                                     trial, seconds, steps, error, ""))
                    elif trial > 5:
                        duration, calls = max(counters)
                        rows.append((case, m, n, comm.size, method, "mpi",
                                     trial-5, duration, steps, error, calls))
                if not comm.bcast(ok):
                    raise AssertionError((case, method, trial))
    finally:
        g.close()
    if not comm.rank:
        print(f"p={comm.size} {case} OK", flush=True)


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    cart = create_cart(world)
    rows = []
    try:
        for case, params in CASES.items():
            run(world, cart, case, *params, rows)
    finally:
        cart.Free()
    if world.rank == 0:
        with Path(f"report/p{world.size}.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("case M N p method mode trial seconds steps error calls".split())
            writer.writerows(rows)
