"""Reference model of the ferrite ISA, written from the spec, not from the RTL.

It runs the same SIMT semantics (warps, per-warp reconvergence stack, barriers,
shared memory, atomics) with a simple schedule and instant memory. For kernels
without data races the final memory must match the hardware exactly, which is
what the differential tests check.
"""
NO_RPC = 0x7FF
M32 = 0xFFFFFFFF


def s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def alu(op, a, b, simm, zimm, imm22, special):
    sh = b & 31
    if op == 0x00: return a + b
    if op == 0x01: return a - b
    if op == 0x02: return a * b
    if op == 0x03: return (s32(a) * s32(b)) >> 16
    if op == 0x04: return a & b
    if op == 0x05: return a | b
    if op == 0x06: return a ^ b
    if op == 0x07: return a << sh
    if op == 0x08: return a >> sh
    if op == 0x09: return s32(a) >> sh
    if op == 0x0a: return int(s32(a) < s32(b))
    if op == 0x0b: return int(a < b)
    if op == 0x0c: return a if s32(a) < s32(b) else b
    if op == 0x0d: return b if s32(a) < s32(b) else a
    if op == 0x0e: return int(a == b)
    if op == 0x10: return a + simm
    if op == 0x11: return a & zimm
    if op == 0x12: return a | zimm
    if op == 0x13: return a ^ zimm
    if op == 0x14: return a << (simm & 31)
    if op == 0x15: return a >> (simm & 31)
    if op == 0x16: return s32(a) >> (simm & 31)
    if op == 0x17: return int(s32(a) < s32(simm))
    if op == 0x18: return imm22 << 10
    if op == 0x19: return special
    return 0


class Warp:
    def __init__(self, wid, n, lanes, entry):
        self.wid = wid
        self.regs = [[0] * 16 for _ in range(lanes)]
        # stack entries: [pc, mask (set of lanes), rpc]
        self.stack = [[entry, set(range(n)), NO_RPC]]
        self.at_bar = False

    @property
    def done(self):
        return not self.stack


def run(prog, mem, nctaid, ntid, params=(), warps=4, lanes=8, smem_words=1024, max_steps=10_000_000):
    """Run a kernel on `mem` (a list of ints, modified in place). Returns instruction count."""
    params = list(params) + [0] * (8 - len(params))
    steps = 0
    for cta in range(nctaid):
        smem = [0] * smem_words
        ws = [Warp(w, min(lanes, ntid - w * lanes), lanes, 0) for w in range((ntid + lanes - 1) // lanes)]
        if len(ws) > warps:
            raise ValueError("block too large")
        while any(not w.done for w in ws):
            progressed = False
            for w in ws:
                if w.done or w.at_bar:
                    continue
                top = w.stack[-1]
                if not top[1] or top[0] == top[2]:
                    w.stack.pop()
                    progressed = True
                    continue
                pc, mask, _ = top
                word = prog[pc]
                op, rd, rs1, rs2 = word >> 26, word >> 22 & 15, word >> 18 & 15, word >> 14 & 15
                imm = word & 0x3FFF
                simm = imm - 0x4000 if imm & 0x2000 else imm
                target, rpc = word >> 11 & 0x7FF, word & 0x7FF
                top[0] = pc + 1
                steps += 1
                progressed = True
                if steps > max_steps:
                    raise RuntimeError("step limit")
                rv = lambda l, r: 0 if r == 0 else w.regs[l][r]
                if op < 0x20:
                    for l in mask:
                        sp = imm & 15
                        special = [w.wid * lanes + l, ntid, cta, nctaid, l, w.wid, 0, 0][sp] if sp < 8 else params[sp - 8]
                        y = alu(op, rv(l, rs1), rv(l, rs2), simm & M32, imm, word & 0x3FFFFF, special) & M32
                        if rd:
                            w.regs[l][rd] = y
                elif op in (0x20, 0x21, 0x22, 0x23, 0x24):
                    # lanes in order; for stores to the same word the highest lane wins (as in hardware)
                    for l in sorted(mask):
                        a = (rv(l, rs1) + simm) & M32
                        if op == 0x20:
                            if rd: w.regs[l][rd] = mem[a]
                        elif op == 0x21:
                            mem[a] = rv(l, rs2)
                        elif op == 0x22:
                            if rd: w.regs[l][rd] = smem[a % smem_words]
                        elif op == 0x23:
                            pass
                        else:
                            old = mem[a]
                            mem[a] = (old + rv(l, rs2)) & M32
                            if rd: w.regs[l][rd] = old
                    if op == 0x23:
                        # shared stores: the lowest lane writing a word wins
                        for l in sorted(mask, reverse=True):
                            smem[(rv(l, rs1) + simm) % smem_words] = rv(l, rs2)
                elif op in (0x30, 0x31):
                    taken = {l for l in mask if (rv(l, rd) != 0) == (op == 0x31)}
                    fall = mask - taken
                    if not taken:
                        pass
                    elif not fall:
                        top[0] = target
                    else:
                        halves = [(p, m) for p, m in ((pc + 1, fall), (target, taken)) if p != rpc]
                        if top[2] == rpc:
                            w.stack.pop()
                        else:
                            top[0] = rpc
                        for p, m in halves:
                            w.stack.append([p, m, rpc])
                elif op == 0x32:
                    top[0] = target
                elif op == 0x33:
                    w.at_bar = True
                elif op == 0x34:
                    for e in w.stack:
                        e[1] = e[1] - mask
            live = [w for w in ws if not w.done]
            if live and all(w.at_bar for w in live):
                for w in live:
                    w.at_bar = False
            elif not progressed:
                raise RuntimeError("deadlock")
    return steps
