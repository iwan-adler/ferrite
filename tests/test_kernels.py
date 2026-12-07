"""Real kernels on the RTL, checked against NumPy."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ferrite.kernels import histogram, mandelbrot, matmul, reduce_sum, vecadd
from ferrite.sim import Gpu

GPU = Gpu(cores=2, warps=8, lanes=8)
rng = np.random.default_rng(1)


def test_vecadd():
    a, b = rng.integers(0, 1 << 30, 1000), rng.integers(0, 1 << 30, 1000)
    c, _ = vecadd(GPU, a, b)
    assert np.array_equal(c, (a + b).astype(np.uint32))


def test_matmul_naive_and_tiled():
    a = rng.integers(-100, 100, (32, 32))
    b = rng.integers(-100, 100, (32, 32))
    for tiled in (False, True):
        c, _ = matmul(GPU, a, b, tiled=tiled)
        assert np.array_equal(c, a @ b), tiled


def test_reduce():
    x = rng.integers(-1000, 1000, 5000)
    s, _ = reduce_sum(GPU, x)
    assert s == x.sum()


def test_histogram():
    x = rng.integers(0, 256, 3000)
    h, _ = histogram(GPU, x)
    assert np.array_equal(h, np.bincount(x, minlength=256))


def test_mandelbrot():
    img, _ = mandelbrot(GPU, 64, 32, max_iter=64)
    ref = mandelbrot_ref(64, 32, 64)
    assert np.array_equal(img, ref)


def mandelbrot_ref(w, h, max_iter, x0=-2.25, y0=-1.25, step=None):
    """Same Q16.16 arithmetic as the kernel, in Python."""
    from ferrite.kernels import mandel_params
    p = mandel_params(w, h, max_iter, x0, y0, step)
    q = lambda a, b: (a * b) >> 16
    out = np.zeros((h, w), np.int64)
    for py in range(h):
        for px in range(w):
            cx, cy = px * p["step"] + p["x0"], py * p["step"] + p["y0"]
            zx = zy = it = 0
            while True:
                zx2, zy2 = q(zx, zx), q(zy, zy)
                if zx2 + zy2 > 4 << 16:
                    break
                zy = 2 * q(zx, zy) + cy
                zx = zx2 - zy2 + cx
                it += 1
                if it >= max_iter:
                    break
            out[py, px] = it
    return out
