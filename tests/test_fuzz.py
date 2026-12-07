"""Differential test: random divergent kernels on the RTL vs the reference model."""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ferrite import emu
from ferrite.asm import assemble
from ferrite.fuzz import CNT, INP, Gen
from ferrite.sim import Gpu

# (cores, warps, lanes, requests in flight)
CONFIGS = [(1, 2, 4, 2), (2, 4, 8, 16), (3, 3, 4, 4), (2, 2, 8, 8), (1, 8, 8, 2)]


def check(seed, verbose=False):
    r = random.Random(seed)
    cores, warps, lanes, inflight = CONFIGS[seed % len(CONFIGS)]
    gpu = Gpu(cores, warps, lanes, latency=r.choice([1, 5, 20, 60]), inflight=inflight)
    ntid = r.randrange(1, warps * lanes + 1)
    nctaid = r.randrange(1, 5)
    src = Gen(seed, ntid).program()
    prog = assemble(src)
    mem = np.zeros(16384, np.uint32)
    mem[INP:INP + 256] = np.random.default_rng(seed).integers(0, 2**32, 256, dtype=np.uint32)
    ref = [int(x) for x in mem]
    emu.run(prog, ref, nctaid, ntid, warps=warps, lanes=lanes)
    out, st = gpu.run(prog, mem, nctaid, ntid)
    ok = np.array_equal(out, np.array(ref, dtype=np.uint32))
    if verbose or not ok:
        diff = np.nonzero(out != np.array(ref, dtype=np.uint32))[0]
        print(f"seed {seed}: cfg {cores}x{warps}x{lanes} ntid {ntid} nctaid {nctaid} "
              f"{len(prog)} instrs, divergent branches {st['divergent']}, simt eff {st['simt_efficiency']:.2f}"
              + ("" if ok else f"  MISMATCH at {diff[:8]}"))
    return ok, st


def test_random_kernels():
    bad = [s for s in range(40) if not check(s)[0]]
    assert not bad, f"mismatching seeds: {bad}"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fails, div = 0, 0
    for s in range(start, start + n):
        ok, st = check(s, verbose=False)
        fails += not ok
        div += st["divergent"]
    print(f"{n} random kernels: {n - fails} match the reference model, {div} divergent branches exercised")
    sys.exit(1 if fails else 0)
