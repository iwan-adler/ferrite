; c[i] = a[i] + b[i]        p0 = a, p1 = b, p2 = c, p3 = n
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    mul   r2, r2, r3
    add   r1, r1, r2          ; i = ctaid * ntid + tid
    s2r   r4, %p3
    slt   r5, r1, r4
    bz    r5, done            ; threads past the end leave
    s2r   r6, %p0
    add   r6, r6, r1
    ld    r7, [r6]
    s2r   r6, %p1
    add   r6, r6, r1
    ld    r8, [r6]
    add   r7, r7, r8
    s2r   r6, %p2
    add   r6, r6, r1
    st    [r6], r7
done:
    exit
