; out[i] = in[(i * stride) mod n]: stride 1 is perfectly coalesced, larger strides are not.
; p0 = in, p1 = out, p2 = n (power of two), p3 = stride
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    mul   r2, r2, r3
    add   r1, r1, r2
    s2r   r4, %p2
    slt   r5, r1, r4
    bz    r5, out
    s2r   r6, %p3
    mul   r6, r1, r6
    addi  r4, r4, -1
    and   r6, r6, r4
    s2r   r7, %p0
    add   r7, r7, r6
    ld    r8, [r7]
    s2r   r7, %p1
    add   r7, r7, r1
    st    [r7], r8
out:
    exit
