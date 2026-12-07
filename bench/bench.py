"""Benchmarks on the cycle-accurate RTL. Writes bench/results.json and figures in docs/.

    python bench/bench.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from ferrite.kernels import gather, mandelbrot, matmul, reduce_sum  # noqa: E402
from ferrite.sim import Gpu  # noqa: E402

res = {}
rng = np.random.default_rng(0)


def show(title, rows, cols):
    print(f"\n{title}")
    print("  " + "  ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print("  " + "  ".join(f"{r[c]:>12.3f}" if isinstance(r[c], float) else f"{r[c]:>12}" for c in cols))


# 1. latency hiding: more warps keep more memory requests in flight
x = rng.integers(0, 1 << 31, 8192)
rows = []
for w in (1, 2, 4, 8):
    out, st = gather(Gpu(1, w, 8, latency=50), x, 1)
    assert np.array_equal(out, x.astype(np.uint32))
    rows.append({"warps": w, "cycles": st["cycles"], "mem_tx": st["mem_tx"]})
for r in rows:
    r["speedup"] = rows[0]["cycles"] / r["cycles"]
res["latency_hiding"] = rows
show("copy 8192 words, 1 core, 8 lanes, 50-cycle memory", rows, ["warps", "cycles", "mem_tx", "speedup"])

# 2. coalescing: strided access needs one transaction per lane
rows = []
for s in (1, 2, 4, 8):
    out, st = gather(Gpu(1, 8, 8, latency=50), x, s)
    assert np.array_equal(out, x[(np.arange(len(x)) * s) % len(x)].astype(np.uint32))
    rows.append({"stride": s, "cycles": st["cycles"], "mem_tx": st["mem_tx"],
                 "load_tx_per_warp": (st["mem_tx"] - len(x) // 4) // (len(x) // 8)})
res["coalescing"] = rows
show("gather with stride, 1 core x 8 warps x 8 lanes", rows, ["stride", "cycles", "mem_tx", "load_tx_per_warp"])

# 3. shared-memory tiling
a = rng.integers(-50, 50, (64, 64)); b = rng.integers(-50, 50, (64, 64))
rows = []
for tiled in (False, True):
    c, st = matmul(Gpu(4, 8, 8, latency=50), a, b, tiled=tiled)
    assert np.array_equal(c, a @ b)
    rows.append({"kernel": "tiled" if tiled else "naive", "cycles": st["cycles"], "mem_tx": st["mem_tx"],
                 "smem_cycles": st["smem_cycles"]})
res["matmul64"] = rows
show("64x64 matmul, 4 cores x 8 warps x 8 lanes", rows, ["kernel", "cycles", "mem_tx", "smem_cycles"])

# 4. scaling with cores (compute bound, heavily divergent)
rows = []
for cores in (1, 2, 4, 8):
    img, st = mandelbrot(Gpu(cores, 8, 8), 128, 64, 128)
    rows.append({"cores": cores, "cycles": st["cycles"], "ipc": round(st["ipc"], 2),
                 "simt_efficiency": round(st["simt_efficiency"], 3), "divergent_branches": st["divergent"]})
for r in rows:
    r["speedup"] = round(rows[0]["cycles"] / r["cycles"], 2)
res["mandelbrot_scaling"] = rows
show("Mandelbrot 128x64, 128 iterations", rows, ["cores", "cycles", "ipc", "speedup", "simt_efficiency"])

# 5. reduction
v = rng.integers(-1000, 1000, 20000)
s, st = reduce_sum(Gpu(4, 8, 8, latency=50), v, blocks=8)
assert s == v.sum()
res["reduce20000"] = {"cycles": st["cycles"], "mem_tx": st["mem_tx"]}
print(f"\nsum of 20000 ints, 4 cores: {st['cycles']} cycles, {st['mem_tx']} transactions")

# figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

img, st = mandelbrot(Gpu(4, 8, 8), 512, 256, 256, y0=-0.75, step=3.0 / 512)
res["render"] = {"size": "512x256", "max_iter": 256, "cycles": st["cycles"],
                 "simt_efficiency": round(st["simt_efficiency"], 3), "ipc": round(st["ipc"], 2)}
plt.imsave(os.path.join(ROOT, "docs", "mandelbrot.png"), np.log1p(img), cmap="magma")
print(f"\nrendered 512x256 Mandelbrot: {st['cycles']} cycles, SIMT efficiency {st['simt_efficiency']:.2f}")

_, st = gather(Gpu(1, 8, 8, latency=50), x[:2048], 1, trace=True)
t = st["trace"]
fig, ax = plt.subplots(figsize=(10, 2.6))
t0 = t[:, 0].min()
sel = t[:, 0] < t0 + 400
ax.scatter(t[sel, 0] - t0, t[sel, 2], marker="|", s=60, c=t[sel, 2], cmap="tab10")
ax.set_xlabel("cycle"); ax.set_ylabel("warp issuing"); ax.set_yticks(range(8))
ax.set_title("one core, 8 warps, 50-cycle memory: while some warps wait for data, others issue")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "timeline.png"), dpi=130)

with open(os.path.join(ROOT, "bench", "results.json"), "w") as f:
    json.dump(res, f, indent=1)
