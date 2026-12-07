# ferrite

**A GPU, designed from scratch in Verilog.** SIMT compute cores that run
thousands of threads in lockstep warps, with hardware branch divergence and
reconvergence, a warp scheduler that hides memory latency, a coalescing
load/store unit, banked shared memory with barriers, global atomics, and a
dispatcher that spreads thread blocks across cores. It comes with its own
instruction set, an assembler that computes reconvergence points the way a GPU
compiler does, a reference model, and kernels for matrix multiply, reductions,
histograms and fractals.

![Mandelbrot set rendered by the RTL](docs/mandelbrot.png)

*Rendered by the Verilog GPU in cycle-accurate simulation: 512×256 pixels,
up to 256 iterations each, 5.3 M cycles on 4 cores. Threads in the same warp
escape after different iteration counts, so the warps diverge constantly. The
hardware still keeps 93 % of lanes busy.*

## Architecture

```
            host: upload kernel, set params, launch(grid, block)
                              |
                    +---------v----------+
                    |  block dispatcher  |   hands thread blocks to idle cores
                    +--+------+------+---+
                       |      |      |
                +------v-+ +--v-----+ +------v-+
                | core 0 | | core 1 | | core N |   each: WARPS x LANES threads
                +---+----+ +---+----+ +---+----+
                    |          |          |
                 +--v----------v----------v--+
                 |  round-robin memory arbiter |   128-bit lines, tagged, in order
                 +-------------+--------------+
                               |
                            DRAM (modelled in the testbench, configurable latency)
```

Inside a core (`rtl/ferrite_core.v`):

* **Warps and the scheduler.** A block of up to `WARPS × LANES` threads is split
  into warps. Every cycle a round-robin scheduler picks a warp that is not
  waiting on memory or a barrier and issues its next instruction to all lanes.
  Execution is single-cycle, so ALU work never stalls. The extra warps exist to
  cover memory latency.
* **Divergence and reconvergence.** Each warp has a stack of
  `(pc, active mask, reconvergence pc)` entries. On a branch where some lanes
  go one way and some the other, the current entry parks at the reconvergence
  point and both halves are pushed. A half pops when it reaches that point, and
  once both have popped the full warp continues together. Two refinements keep
  the stack shallow: a half that starts at the join point is not pushed, and a
  loop's back-edge reuses its entry instead of growing the stack each
  iteration. `exit` removes the exiting lanes from every entry.
* **Load/store unit.** Global accesses are *coalesced*: lanes that hit the
  same 4-word line share one request. Requests from different warps overlap:
  once one instruction's last line has been sent, the next memory instruction
  can start, with up to 16 lines in flight per core. Responses write back
  lane by lane through a per-request record of which lanes and words they
  serve.
* **Shared memory** is split into `LANES` word-interleaved banks. Each cycle
  every bank serves one address and broadcasts it to all lanes that asked for
  that word. Lanes that want a different word in an already-used bank wait for
  the next cycle, which is a bank conflict.
* **Barriers** (`bar`) hold each warp until every live warp of the block has
  arrived. **Atomics** (`atom`) are performed at the memory and return the old
  value.

### Instruction set

32-bit instructions, 16 registers per thread (`r0` is zero), word-addressed
memory. Full list in `rtl/ferrite_isa.vh`.

| class | instructions |
|---|---|
| integer | `add sub mul and or xor shl shr sra slt sltu min max seq` and immediate forms |
| fixed point | `mulq`: signed Q16.16 multiply |
| constants | `lui`, `li` (pseudo), `s2r` reads `%tid %ntid %ctaid %nctaid %lane %warp %core %clock %p0..%p7` |
| memory | `ld st` (global), `lds sts` (shared), `atom` (global atomic add) |
| control | `bz bnz jmp bar exit` |

Branches carry their reconvergence point in the encoding. `ferrite/asm.py`
fills it in: it builds the control-flow graph, computes post-dominators, and
uses each branch's **immediate post-dominator**, which is what CUDA compilers
do for pre-Volta GPUs.

```asm
loop:
    mulq  r7, r2, r2         ; zx^2
    mulq  r8, r3, r3         ; zy^2
    add   r9, r7, r8
    slt   r10, r15, r9
    bnz   r10, done          ; this thread escaped, the rest of its warp keeps going
    ...
    bnz   r10, loop
done:
```

## Verification

The RTL is compiled with Verilator into a cycle-accurate simulator
(`sim/tb.cpp`) with a DRAM model, driven from Python.

* **Differential fuzzing.** `ferrite/fuzz.py` writes random kernels with nested
  if/else on per-thread data, loops with per-thread trip counts, loads, stores,
  atomics, shared memory with barriers and early exits. Each runs on the RTL
  under one of five hardware configurations (1 to 3 cores, 2 to 8 warps, 4 or 8
  lanes, 2 to 16 requests in flight, memory latency 1 to 60 cycles) and on
  `ferrite/emu.py`, an independent reference model of the ISA. Final memory
  must match bit for bit. **500 / 500 random kernels match**, exercising
  19,220 divergent branches.
* **Mutation testing.** `tests/mutants.py` plants 7 realistic bugs in the core
  (an exit that leaves lanes on the stack, a coalescer that merges the wrong
  lines, ignored bank conflicts, wrong reconvergence-entry reuse, a dropped
  branch half, a barrier that forgets a warp, an in-flight queue that overflows
  after its counters wrap) and checks that the fuzzer catches each.
  **All 7 are caught.** The last one was a real bug in an earlier version,
  found by these tests.
* **Kernels against NumPy** (`tests/test_kernels.py`): vector add, naive and
  shared-memory tiled matrix multiply, tree reduction, histogram with atomics,
  and Mandelbrot against a Python model of the same Q16.16 arithmetic.

```
python -m pytest tests          # kernels + 40 random kernels
python tests/test_fuzz.py 500   # more fuzzing
python tests/mutants.py         # does the fuzzer catch planted bugs?
```

## Results

All numbers are cycle counts from the RTL simulation (`bench/bench.py`,
raw data in `bench/results.json`).

**Latency hiding.** Copying 8,192 words on one core with a 50-cycle memory:

| warps | cycles | speedup |
|---|---|---|
| 1 | 128,001 | 1.0× |
| 2 | 74,753 | 1.7× |
| 4 | 48,129 | 2.7× |
| 8 | 34,817 | 3.7× |

![warp issue timeline](docs/timeline.png)

**Coalescing.** The same copy with a strided read, `out[i] = in[i·s]`:

| stride | line requests per warp load | cycles |
|---|---|---|
| 1 | 2 | 34,817 |
| 2 | 4 | 40,449 |
| 4 | 8 | 52,097 |
| 8 | 8 | 52,097 |

With stride 1, eight lanes read two lines. From stride 4 on, every lane needs
its own line.

**Shared-memory tiling.** 64×64 integer matrix multiply on 4 cores:

| kernel | cycles | memory requests |
|---|---|---|
| naive (one thread per output) | 127,828 | 99,328 |
| tiled (8×8 tiles in shared memory) | 87,092 | 17,408 |

Tiling cuts DRAM traffic 5.7× and time 1.5×. The single shared memory
pipeline per core becomes the new limit.

**Scaling across cores.** Mandelbrot 128×64, 128 iterations, 8 warps × 8 lanes
per core:

| cores | cycles | instructions per cycle | speedup |
|---|---|---|---|
| 1 | 616,597 | 0.99 | 1.0× |
| 2 | 313,078 | 1.96 | 1.97× |
| 4 | 159,852 | 3.83 | 3.86× |
| 8 | 83,027 | 7.37 | 7.43× |

SIMT efficiency (the share of lanes doing useful work) is 85 % on this image.

**Synthesis.** The RTL synthesizes with Yosys (`synth/synth.ys`). A small
configuration (1 core, 2 warps × 4 lanes) maps to about 17,100 six-input LUTs
and 590 flip-flops, plus 20 memory blocks for the register files, shared-memory
banks and instruction memory (`synth/report.txt`).


## Layout

```
rtl/ferrite_isa.vh     opcodes and encodings
rtl/ferrite_alu.v      one lane's ALU
rtl/ferrite_core.v     scheduler, reconvergence stacks, register files, LSU, shared memory
rtl/ferrite_gpu.v      cores, block dispatcher, memory arbiter
sim/tb.cpp             Verilator harness with a DRAM model and issue traces
ferrite/asm.py         assembler with post-dominator analysis
ferrite/emu.py         reference model
ferrite/fuzz.py        random kernel generator
ferrite/sim.py         build and run the RTL from Python
ferrite/kernels.py     host code for the kernels in kernels/
```

Requires Verilator (5.x), Python 3 with NumPy, and Matplotlib for the figures.

## Limitations

* **No pipeline.** Each core issues one instruction per cycle with fetch,
  decode, register read, execute and write-back in a single cycle. Fine for
  simulation; a real chip would pipeline this and need scoreboarding.
* **Integer only.** Fractals use Q16.16 fixed point. There is no floating point
  unit.
* **No caches.** Every global access goes to DRAM, and the whole GPU shares a
  single port that moves one 128-bit line per cycle.
* **One block per core at a time**, so barriers and shared memory are per core.
* Simulated only, never run on an FPGA. No timing analysis was done; with
  the single-cycle datapath the clock would be slow.
