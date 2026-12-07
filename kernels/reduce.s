; Sum of n int32 values. Each thread sums a grid-strided slice, the block
; combines its partial sums with a tree in shared memory, and thread 0 adds
; the block total to the result with one atomic.
; p0 = data, p1 = n, p2 = result address
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    mul   r4, r2, r3
    add   r4, r4, r1         ; i = global id
    s2r   r5, %nctaid
    mul   r5, r5, r3         ; stride = total threads
    s2r   r6, %p0
    s2r   r7, %p1
    mov   r8, r0             ; partial sum
grid:
    slt   r9, r4, r7
    bz    r9, summed
    add   r10, r6, r4
    ld    r11, [r10]
    add   r8, r8, r11
    add   r4, r4, r5
    jmp   grid
summed:
    sts   [r1], r8
    bar
    shri  r12, r3, 1         ; s = ntid / 2 (ntid is a power of two)
tree:
    slt   r9, r1, r12
    bz    r9, skip
    lds   r10, [r1]
    add   r13, r1, r12
    lds   r11, [r13]
    add   r10, r10, r11
    sts   [r1], r10
skip:
    bar
    shri  r12, r12, 1
    bnz   r12, tree
    bnz   r1, out
    lds   r10, [r0]
    s2r   r6, %p2
    atom  r0, [r6], r10
out:
    exit
