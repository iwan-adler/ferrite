"""Random structured kernels for differential testing (RTL vs reference model).

Programs have nested if/else on per-thread data (so warps diverge), loops with
per-thread trip counts, loads, private stores, atomics, shared memory with
barriers, and early exits. They avoid data races, so the final memory is fully
determined and the hardware must match the reference model bit for bit.
"""
import random

OUT, INP, CNT = 0, 8192, 12288   # memory regions (word addresses)
SLOTS = 16                       # private output words per thread
ALU_R = ["add", "sub", "mul", "mulq", "and", "or", "xor", "shl", "shr", "sra", "slt", "sltu", "min", "max", "seq"]
ALU_I = ["addi", "andi", "ori", "xori", "shli", "shri", "srai", "slti"]
DATA = [f"r{i}" for i in range(1, 10)]   # r10, r11 loop counters; r12 scratch; r13 gid; r14 out ptr; r15 input base


class Gen:
    def __init__(self, seed, ntid, shared=True):
        self.ntid = ntid
        self.r = random.Random(seed)
        self.lines = []
        self.n = 0
        self.slot = 0
        self.shared = shared

    def label(self):
        self.n += 1
        return f"L{self.n}"

    def emit(self, s):
        self.lines.append("    " + s)

    def alu(self):
        r = self.r
        d = r.choice(DATA)
        if r.random() < 0.6:
            self.emit(f"{r.choice(ALU_R)} {d}, {r.choice(DATA + ['r13'])}, {r.choice(DATA)}")
        else:
            op = r.choice(ALU_I)
            imm = r.randrange(0, 32) if op[:2] in ("sh", "sr") else r.randrange(-500, 500) if op in ("addi", "slti") else r.randrange(0, 4096)
            self.emit(f"{op} {d}, {r.choice(DATA + ['r13'])}, {imm}")

    def store(self):
        self.emit(f"st [r14+{self.slot % SLOTS}], {self.r.choice(DATA)}")
        self.slot += 1

    def load(self):
        d, a = self.r.choice(DATA), self.r.choice(DATA + ["r13"])
        self.emit(f"andi r12, {a}, 255")
        self.emit("add r12, r12, r15")
        self.emit(f"ld {d}, [r12]")

    def atomic(self):
        a, v = self.r.choice(DATA + ["r13"]), self.r.choice(DATA)
        self.emit(f"andi r12, {a}, 7")
        self.emit("add r12, r12, r15")
        self.emit(f"atom r0, [r12+{CNT - INP}], {v}")     # old value discarded: the sum is order-independent

    def cond(self):
        a = self.r.choice(DATA + ["r13"])
        c = self.r.choice(DATA)
        k = self.r.choice([1, 2, 3, 4, 8, 16])
        self.emit(f"andi {c}, {a}, {k}")
        return c

    def block(self, depth, budget):
        for _ in range(budget):
            x = self.r.random()
            if depth < 3 and x < 0.15:
                c, el, end = self.cond(), self.label(), self.label()
                self.emit(f"{self.r.choice(['bz', 'bnz'])} {c}, {el}")
                self.block(depth + 1, self.r.randrange(1, 4))
                if self.r.random() < 0.6:
                    self.emit(f"jmp {end}")
                    self.lines.append(f"{el}:")
                    self.block(depth + 1, self.r.randrange(1, 4))
                    self.lines.append(f"{end}:")
                else:
                    self.lines.append(f"{el}:")
                    self.lines.append(f"{end}:")
            elif depth < 2 and x < 0.25:
                ctr, top = f"r{10 + depth}", self.label()
                self.emit(f"andi {ctr}, {self.r.choice(DATA + ['r13'])}, 3")
                self.emit(f"addi {ctr}, {ctr}, 1")
                self.lines.append(f"{top}:")
                self.block(depth + 1, self.r.randrange(1, 3))
                self.emit(f"addi {ctr}, {ctr}, -1")
                self.emit(f"bnz {ctr}, {top}")
            elif x < 0.35:
                self.store()
            elif x < 0.45:
                self.load()
            elif x < 0.5:
                self.atomic()
            elif depth == 0 and self.shared and x < 0.55:
                # every thread writes its own word, then reads a neighbour's after a barrier
                d = self.r.choice(DATA)
                self.emit("s2r r12, %tid")
                self.emit(f"sts [r12], {d}")
                self.emit("bar")
                self.emit("s2r r12, %tid")
                self.emit(f"addi r12, r12, {self.r.randrange(1, max(2, self.ntid))}")
                self.emit("s2r r10, %ntid")
                self.emit("slt r11, r12, r10")       # still inside the block?
                self.emit("sub r12, r12, r10")
                self.emit("mul r11, r11, r10")
                self.emit("add r12, r12, r11")       # (tid + k) mod ntid, branch-free
                self.emit(f"lds {d}, [r12]")
                self.emit("bar")                     # nobody overwrites shared memory until all have read
            else:
                self.alu()

    def program(self):
        self.lines = [
            "    s2r r13, %tid", "    s2r r1, %ctaid", "    s2r r2, %ntid", "    mul r1, r1, r2",
            "    add r13, r13, r1",                       # global thread id
            f"    li r15, {INP}",
            f"    shli r14, r13, {SLOTS.bit_length() - 1}",  # private output slots
        ]
        for i, d in enumerate(DATA):
            self.emit(f"addi {d}, r13, {self.r.randrange(-50, 50)}")
        self.block(0, self.r.randrange(6, 20))
        # tail: some threads leave early
        if self.r.random() < 0.5:
            c, keep, after = self.cond(), self.label(), self.label()
            # sometimes name an explicit join point, as a compiler without
            # post-dominator analysis would; exiting lanes must then also leave
            # the parked entry below them on the stack
            join = f", {after}" if self.r.random() < 0.5 else ""
            self.emit(f"bz {c}, {keep}{join}")
            self.store()
            self.emit("exit")
            self.lines.append(f"{keep}:")
            self.block(1, 3)
            self.lines.append(f"{after}:")
        for i, d in enumerate(DATA[:SLOTS // 2]):
            self.emit(f"st [r14+{SLOTS // 2 + i}], {d}")
        self.emit("exit")
        return "\n".join(self.lines) + "\n"
