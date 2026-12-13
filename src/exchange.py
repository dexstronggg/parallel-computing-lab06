import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .torus import create_cart, ring_sum


def measure(cart, row):
    records = []
    left_right = cart.Shift(1, 1)
    for length in (1, 512, 10000):
        a = np.full(length, float(row.rank + 1))
        target = np.empty_like(a)
        expected = row.size * (row.size + 1) / 2
        for trial in range(6):
            order = ["Allreduce", "Ring"]
            if trial % 2:
                order.reverse()
            for method in order:
                cart.Barrier()
                start = MPI.Wtime()
                if method == "Ring":
                    for _ in range(50):
                        result = ring_sum(cart, a, 1, left_right)
                else:
                    for _ in range(50):
                        row.Allreduce(a, target, op=MPI.SUM)
                    result = target
                duration = (MPI.Wtime() - start) / 50
                maximum = cart.reduce(duration, op=MPI.MAX)
                np.testing.assert_array_equal(result, expected)
                if trial and cart.rank == 0:
                    records.append((cart.size, row.size, length, method,
                                    trial, maximum * 1e6))
    if cart.rank == 0:
        with Path(f"report/exchange{cart.size}.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("p row_size length method trial us".split())
            writer.writerows(records)


if __name__ == "__main__":
    cart = create_cart(MPI.COMM_WORLD)
    try:
        row = cart.Sub((False, True))
        try:
            measure(cart, row)
        finally:
            row.Free()
    finally:
        cart.Free()
