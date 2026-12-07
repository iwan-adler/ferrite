"""Host-side wrappers: lay out memory, launch a kernel, read results back."""
import functools
import os

import numpy as np

from .asm import assemble

KDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels")


@functools.lru_cache(None)
def program(name):
    with open(os.path.join(KDIR, name + ".s")) as f:
        return tuple(assemble(f.read()))


def u32(x):
    return np.asarray(x, dtype=np.int64).astype(np.uint32)


def vecadd(gpu, a, b, block=None):
    n = len(a)
    block = block or gpu.max_threads
    mem = np.zeros(3 * n + 16, np.uint32)
    mem[:n], mem[n:2 * n] = u32(a), u32(b)
    out, st = gpu.run(program("vecadd"), mem, -(-n // block), block, [0, n, 2 * n, n])
    return out[2 * n:3 * n], st


def matmul(gpu, a, b, tiled=False):
    n = a.shape[0]
    assert a.shape == b.shape == (n, n) and n & (n - 1) == 0 and n >= 8
    mem = np.zeros(3 * n * n, np.uint32)
    mem[:n * n], mem[n * n:2 * n * n] = u32(a.ravel()), u32(b.ravel())
    log = n.bit_length() - 1
    if tiled:
        out, st = gpu.run(program("matmul_tiled"), mem, (n // 8) ** 2, 64,
                          [0, n * n, 2 * n * n, n, log, n // 8])
    else:
        block = min(gpu.max_threads, 64)
        out, st = gpu.run(program("matmul_naive"), mem, -(-n * n // block), block,
                          [0, n * n, 2 * n * n, n, log])
    return out[2 * n * n:].view(np.int32).reshape(n, n).astype(np.int64), st


def reduce_sum(gpu, x, blocks=None, block=64):
    n = len(x)
    blocks = blocks or 2 * gpu.cores
    mem = np.zeros(n + 8, np.uint32)
    mem[:n] = u32(x)
    out, st = gpu.run(program("reduce"), mem, blocks, block, [0, n, n])
    return int(out[n].view(np.int32)), st


def histogram(gpu, x):
    n = len(x)
    mem = np.zeros(n + 256, np.uint32)
    mem[:n] = u32(x)
    block = gpu.max_threads
    out, st = gpu.run(program("histogram"), mem, -(-n // block), block, [0, n, n])
    return out[n:n + 256].astype(np.int64), st


def mandel_params(w, h, max_iter, x0=-2.25, y0=-1.25, step=None):
    step = step or 3.0 / w
    return {"x0": int(round(x0 * 65536)), "y0": int(round(y0 * 65536)), "step": int(round(step * 65536))}


def mandelbrot(gpu, w, h, max_iter=64, x0=-2.25, y0=-1.25, step=None, trace=False):
    assert w & (w - 1) == 0
    p = mandel_params(w, h, max_iter, x0, y0, step)
    mem = np.zeros(w * h, np.uint32)
    block = gpu.max_threads
    out, st = gpu.run(program("mandelbrot"), mem, -(-w * h // block), block,
                      [0, w, h, p["x0"], p["y0"], p["step"], max_iter, w.bit_length() - 1], trace=trace)
    return out.reshape(h, w).astype(np.int64), st


def gather(gpu, x, stride, trace=False):
    n = len(x)
    mem = np.zeros(2 * n, np.uint32)
    mem[:n] = u32(x)
    block = gpu.max_threads
    out, st = gpu.run(program("gather"), mem, -(-n // block), block, [0, n, n, stride], trace=trace)
    return out[n:], st
