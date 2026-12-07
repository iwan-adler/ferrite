"""Assembler for the ferrite ISA.

Branches do not need a hand-written reconvergence point: like a GPU compiler,
the assembler builds the control-flow graph, computes post-dominators, and
encodes each branch's immediate post-dominator as the place where diverged
threads meet again.

    label:
        s2r   r1, %tid          ; special registers: %tid %ntid %ctaid %nctaid
        li    r2, 100000        ;   %lane %warp %core %clock %p0..%p7
        ld    r3, [r1+8]
        bz    r3, label         ; optional third operand overrides the join point
"""
import re

OPS = {
    "add": 0x00, "sub": 0x01, "mul": 0x02, "mulq": 0x03, "and": 0x04, "or": 0x05, "xor": 0x06,
    "shl": 0x07, "shr": 0x08, "sra": 0x09, "slt": 0x0a, "sltu": 0x0b, "min": 0x0c, "max": 0x0d, "seq": 0x0e,
    "addi": 0x10, "andi": 0x11, "ori": 0x12, "xori": 0x13, "shli": 0x14, "shri": 0x15, "srai": 0x16, "slti": 0x17,
    "lui": 0x18, "s2r": 0x19,
    "ld": 0x20, "st": 0x21, "lds": 0x22, "sts": 0x23, "atom": 0x24,
    "bz": 0x30, "bnz": 0x31, "jmp": 0x32, "bar": 0x33, "exit": 0x34, "nop": 0x3f,
}
R_OPS = {k for k, v in OPS.items() if v < 0x10}
I_OPS = {k for k, v in OPS.items() if 0x10 <= v < 0x18}
SPECIAL = {"tid": 0, "ntid": 1, "ctaid": 2, "nctaid": 3, "lane": 4, "warp": 5, "core": 6, "clock": 7,
           **{f"p{i}": 8 + i for i in range(8)}}
NO_RPC = 0x7FF


class AsmError(Exception):
    pass


def _reg(s):
    m = re.fullmatch(r"r(\d+)", s.strip())
    if not m or int(m.group(1)) > 15:
        raise AsmError(f"bad register {s!r}")
    return int(m.group(1))


def _int(s):
    return int(s.strip(), 0)


def _mem(s):
    m = re.fullmatch(r"\[\s*(r\d+)\s*(?:([+-])\s*(\w+))?\s*\]", s.strip())
    if not m:
        raise AsmError(f"bad address {s!r}")
    off = _int(m.group(3)) if m.group(3) else 0
    off = -off if m.group(2) == "-" else off
    if not -8192 <= off < 8192:
        raise AsmError(f"offset {off} out of range")
    return _reg(m.group(1)), off


def _split(line):
    line = line.split(";")[0].split("#")[0].strip()
    if not line:
        return None, []
    parts = line.split(None, 1)
    args = re.split(r",(?![^\[]*\])", parts[1]) if len(parts) > 1 else []
    return parts[0].lower(), [a.strip() for a in args]


def parse(src):
    """Return (instructions, labels); each instruction is (mnemonic, args, source line)."""
    ins, labels = [], {}
    for n, raw in enumerate(src.splitlines(), 1):
        line = raw
        while True:
            m = re.match(r"\s*([A-Za-z_.][\w.]*):", line)
            if not m:
                break
            labels[m.group(1)] = len(ins)
            line = line[m.end():]
        op, args = _split(line)
        if op is None:
            continue
        # pseudo-instructions
        if op == "li":
            rd, v = args[0], _int(args[1]) & 0xFFFFFFFF
            sv = v - (1 << 32) if v >> 31 else v
            if -8192 <= sv < 8192:
                ins.append(("addi", [rd, "r0", str(sv)], n))
            else:
                ins.append(("lui", [rd, str(v >> 10)], n))
                if v & 0x3FF:
                    ins.append(("ori", [rd, rd, str(v & 0x3FF)], n))
            continue
        if op == "mov":
            ins.append(("add", [args[0], args[1], "r0"], n))
            continue
        if op not in OPS:
            raise AsmError(f"line {n}: unknown instruction {op!r}")
        ins.append((op, args, n))
    return ins, labels


def successors(ins, labels):
    """Control-flow successors of every instruction; -1 is the exit node."""
    succ = []
    for i, (op, args, _) in enumerate(ins):
        if op == "exit":
            succ.append([-1])
        elif op == "jmp":
            succ.append([labels[args[0]]])
        elif op in ("bz", "bnz"):
            succ.append(sorted({labels[args[1]], i + 1}))
        else:
            succ.append([i + 1] if i + 1 < len(ins) else [-1])
    return succ


def immediate_post_dominators(succ):
    """ipdom[i] for every instruction (-1 when threads only meet again at exit)."""
    n = len(succ)
    every = set(range(n)) | {-1}
    pdom = {i: set(every) for i in range(n)}
    pdom[-1] = {-1}
    changed = True
    while changed:
        changed = False
        for i in reversed(range(n)):
            new = {i} | set.intersection(*(pdom[s] for s in succ[i]))
            if new != pdom[i]:
                pdom[i], changed = new, True
    ipdom = []
    for i in range(n):
        strict = pdom[i] - {i}
        # the closest strict post-dominator is the one whose own set is everything else
        best = next((d for d in strict if pdom[d] == strict), -1)
        ipdom.append(best)
    return ipdom


def assemble(src):
    """Assemble source text into a list of 32-bit words."""
    ins, labels = parse(src)
    for op, args, n in ins:
        for a in args:
            if op in ("bz", "bnz", "jmp") and a in labels:
                continue
    try:
        ipdom = immediate_post_dominators(successors(ins, labels))
    except KeyError as e:
        raise AsmError(f"unknown label {e}") from None
    words = []
    for i, (op, args, n) in enumerate(ins):
        o = OPS[op] << 26
        try:
            if op in R_OPS:
                w = o | _reg(args[0]) << 22 | _reg(args[1]) << 18 | _reg(args[2]) << 14
            elif op in I_OPS:
                imm = _int(args[2])
                if not -8192 <= imm < 16384:
                    raise AsmError(f"immediate {imm} out of range")
                w = o | _reg(args[0]) << 22 | _reg(args[1]) << 18 | (imm & 0x3FFF)
            elif op == "lui":
                w = o | _reg(args[0]) << 22 | (_int(args[1]) & 0x3FFFFF)
            elif op == "s2r":
                name = args[1].lstrip("%")
                if name not in SPECIAL:
                    raise AsmError(f"unknown special register {args[1]!r}")
                w = o | _reg(args[0]) << 22 | SPECIAL[name]
            elif op in ("ld", "lds"):
                base, off = _mem(args[1])
                w = o | _reg(args[0]) << 22 | base << 18 | (off & 0x3FFF)
            elif op in ("st", "sts"):
                base, off = _mem(args[0])
                w = o | base << 18 | _reg(args[1]) << 14 | (off & 0x3FFF)
            elif op == "atom":
                base, off = _mem(args[1])
                w = o | _reg(args[0]) << 22 | base << 18 | _reg(args[2]) << 14 | (off & 0x3FFF)
            elif op in ("bz", "bnz"):
                join = labels[args[2]] if len(args) > 2 else ipdom[i]
                w = o | _reg(args[0]) << 22 | labels[args[1]] << 11 | (NO_RPC if join < 0 else join)
            elif op == "jmp":
                w = o | labels[args[0]] << 11
            else:
                w = o
        except (IndexError, ValueError) as e:
            raise AsmError(f"line {n}: {op} {', '.join(args)}: {e}") from None
        except AsmError as e:
            raise AsmError(f"line {n}: {e}") from None
        except KeyError as e:
            raise AsmError(f"line {n}: unknown label {e}") from None
        words.append(w)
    if len(words) >= NO_RPC:
        raise AsmError("program too long")
    return words


def disassemble(w):
    names = {v: k for k, v in OPS.items()}
    op = names.get(w >> 26, f"?{w >> 26:#x}")
    rd, rs1, rs2, imm = w >> 22 & 15, w >> 18 & 15, w >> 14 & 15, w & 0x3FFF
    simm = imm - 0x4000 if imm & 0x2000 else imm
    if op in R_OPS:
        return f"{op} r{rd}, r{rs1}, r{rs2}"
    if op in I_OPS:
        return f"{op} r{rd}, r{rs1}, {simm}"
    if op in ("bz", "bnz"):
        return f"{op} r{rd}, {w >> 11 & 0x7FF}, join {w & 0x7FF}"
    return op
