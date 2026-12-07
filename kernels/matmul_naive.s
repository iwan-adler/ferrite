; C = A x B for n x n int32 matrices, one thread per element.
; p0 = A, p1 = B, p2 = C, p3 = n. Block = one row strip of 32 columns.
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    s2r   r4, %p3            ; n
    mul   r5, r2, r3
    add   r5, r5, r1         ; linear id
    mul   r6, r4, r4
    slt   r7, r5, r6
    bz    r7, out
    ; row = id / n, col = id % n   (n is a power of two: p4 = log2 n)
    s2r   r8, %p4
    shr   r9, r5, r8         ; row
    addi  r10, r4, -1
    and   r10, r5, r10       ; col
    s2r   r11, %p0
    mul   r12, r9, r4
    add   r11, r11, r12      ; &A[row][0]
    s2r   r12, %p1
    add   r12, r12, r10      ; &B[0][col]
    mov   r13, r0            ; acc
    mov   r14, r4            ; k
loop:
    ld    r6, [r11]
    ld    r7, [r12]
    mul   r6, r6, r7
    add   r13, r13, r6
    addi  r11, r11, 1
    add   r12, r12, r4
    addi  r14, r14, -1
    bnz   r14, loop
    s2r   r6, %p2
    add   r6, r6, r5
    st    [r6], r13
out:
    exit
