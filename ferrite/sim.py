"""Run kernels on the Verilated RTL.

    from ferrite.sim import Gpu
    gpu = Gpu(cores=2, warps=4, lanes=8)
    mem, stats = gpu.run(words, mem, nctaid=4, ntid=32, params=[...])
"""
import json
import os
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = [os.path.join(ROOT, "rtl", f) for f in ("ferrite_gpu.v", "ferrite_core.v", "ferrite_alu.v")]


def build(cores, warps, lanes, depth=8, smem_words=1024, inflight=16):
    """Compile the RTL for one configuration with Verilator (cached)."""
    name = f"c{cores}w{warps}l{lanes}d{depth}s{smem_words}q{inflight}"
    out = os.path.join(ROOT, "build", name)
    exe = os.path.join(out, "ferrite_sim")
    srcs = RTL + [os.path.join(ROOT, "sim", "tb.cpp"), os.path.join(ROOT, "rtl", "ferrite_isa.vh")]
    if os.path.exists(exe) and os.path.getmtime(exe) > max(os.path.getmtime(s) for s in srcs):
        return exe
    os.makedirs(out, exist_ok=True)
    subprocess.run(
        ["verilator", "--cc", "--exe", "--build", "-O3", "-Wno-WIDTH", "-Wno-fatal", "-j", "4",
         f"-I{ROOT}/rtl", f"-GCORES={cores}", f"-GWARPS={warps}", f"-GLANES={lanes}",
         f"-GDEPTH={depth}", f"-GSMEM_WORDS={smem_words}", f"-GINFLIGHT={inflight}", "--top-module", "ferrite_gpu",
         "-Mdir", out, *RTL[:3], os.path.join(ROOT, "sim", "tb.cpp"), "-o", "ferrite_sim",
         "-CFLAGS", "-O2"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return exe


class Gpu:
    def __init__(self, cores=2, warps=4, lanes=8, depth=8, smem_words=1024, latency=20, inflight=16):
        self.cores, self.warps, self.lanes = cores, warps, lanes
        self.latency = latency
        self.exe = build(cores, warps, lanes, depth, smem_words, inflight)

    @property
    def max_threads(self):
        return self.warps * self.lanes

    def run(self, prog, mem, nctaid, ntid, params=(), trace=False, latency=None):
        """Run a kernel. `mem` is a uint32 array (global memory). Returns (new mem, stats)."""
        if ntid > self.max_threads:
            raise ValueError(f"block of {ntid} threads > {self.max_threads}")
        mem = np.asarray(mem, dtype=np.uint32)
        with tempfile.TemporaryDirectory() as d:
            p = lambda f: os.path.join(d, f)
            np.asarray(prog, dtype=np.uint32).tofile(p("prog.bin"))
            mem.tofile(p("mem_in.bin"))
            job = {"prog": p("prog.bin"), "mem_in": p("mem_in.bin"), "mem_out": p("mem_out.bin"),
                   "mem_words": len(mem), "latency": latency or self.latency,
                   "nctaid": nctaid, "ntid": ntid}
            for i, v in enumerate(params):
                job[f"p{i}"] = int(v) & 0xFFFFFFFF
            if trace:
                job["trace"] = p("trace.txt")
            with open(p("job.txt"), "w") as f:
                f.writelines(f"{k} {v}\n" for k, v in job.items())
            r = subprocess.run([self.exe, p("job.txt")], capture_output=True, text=True)
            if r.returncode not in (0, 1) or not r.stdout:
                raise RuntimeError(r.stderr)
            stats = json.loads(r.stdout)
            if stats["timeout"]:
                raise RuntimeError("kernel timed out")
            if stats["stack_overflow"]:
                raise RuntimeError("reconvergence stack overflow")
            out = np.fromfile(p("mem_out.bin"), dtype=np.uint32)
            if trace:
                stats["trace"] = np.loadtxt(p("trace.txt"), dtype=np.int64, ndmin=2)
        stats["simt_efficiency"] = stats["lane_ops"] / max(1, stats["issued"] * self.lanes)
        stats["ipc"] = stats["issued"] / max(1, stats["cycles"])
        return out, stats
