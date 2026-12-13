import numpy as np
from mpi4py import MPI

from .torus import Blocks, conjugate_gradient_method, create_cart, dot, multiply


def check(world, cart, m, n, zero=False):
    rng = np.random.default_rng(m*100+n)
    a = rng.normal(size=(m, n))
    b = np.zeros(m) if zero else rng.normal(size=m)
    x = rng.normal(size=n)
    data = Blocks(world, cart, a if not world.rank else None,
                  b if not world.rank else None)
    neighbours = (cart.Shift(0, 1), cart.Shift(1, 1))
    part = np.pad(x, (0, data.w*cart.dims[1]-n))[data.cols]
    ax = multiply(cart, data.a, part, 1, neighbours)
    atb = multiply(cart, data.a.T, data.b, 0, neighbours)
    np.testing.assert_allclose(ax[:m], a @ x, atol=1e-12)
    np.testing.assert_allclose(atb[:n], a.T @ b, atol=1e-12)
    np.testing.assert_allclose(dot(cart, part, part, neighbours[1]), x @ x)
    result, _, steps = conjugate_gradient_method(data, cart, 1e-11)
    np.testing.assert_allclose(result, np.linalg.lstsq(a, b, rcond=None)[0],
                               rtol=1e-8, atol=1e-9)
    assert not zero or steps == 0


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    cart = create_cart(world)
    try:
        for args in [(11, 5), (3, 7), (2, 1), (8, 4, True), (12, 6)]:
            check(world, cart, *args)
        if not world.rank:
            print(f"p={world.size}: all checks passed")
    finally:
        cart.Free()
