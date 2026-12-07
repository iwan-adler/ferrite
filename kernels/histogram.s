; 256-bin histogram of bytes with global atomics. p0 = data, p1 = n, p2 = bins
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    mul   r2, r2, r3
    add   r1, r1, r2
    s2r   r4, %p1
    slt   r5, r1, r4
    bz    r5, out
    s2r   r6, %p0
    add   r6, r6, r1
    ld    r7, [r6]
    andi  r7, r7, 255
    s2r   r8, %p2
    add   r8, r8, r7
    li    r9, 1
    atom  r0, [r8], r9
out:
    exit
