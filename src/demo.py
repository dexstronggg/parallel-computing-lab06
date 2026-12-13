from mpi4py import MPI
import numpy as np

from .torus import create_cart, ring_sum


def demo(world, cart):
    rank = cart.Get_rank()
    up, down = cart.Shift(0, 1)
    left, right = cart.Shift(1, 1)
    a = np.array([rank, rank + 1], dtype=np.int64)
    row = ring_sum(cart, a, 1, (left, right))
    total = ring_sum(cart, row, 0, (up, down))
    n = cart.size
    np.testing.assert_array_equal(total, [n*(n-1)//2, n*(n+1)//2])
    records = cart.gather((rank, world.rank, cart.coords, up, down, left, right,
                           a.tolist(), row.tolist(), total.tolist()))
    if rank == 0:
        print("cart world coords up down left right a row total")
        for record in sorted(records):
            print(*record)


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    cart = create_cart(world)
    try:
        demo(world, cart)
    finally:
        cart.Free()
