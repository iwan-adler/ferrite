; Mandelbrot set in Q16.16 fixed point, one thread per pixel.
; p0 = out, p1 = width, p2 = height, p3 = x0, p4 = y0, p5 = step, p6 = max iterations, p7 = log2 width
; Neighbouring pixels escape after different iteration counts, so warps diverge constantly.
    s2r   r1, %tid
    s2r   r2, %ctaid
    s2r   r3, %ntid
    mul   r2, r2, r3
    add   r1, r1, r2         ; pixel
    s2r   r4, %p1
    s2r   r5, %p2
    mul   r6, r4, r5
    slt   r7, r1, r6
    bz    r7, out
    s2r   r8, %p7
    shr   r9, r1, r8         ; py
    addi  r10, r4, -1
    and   r10, r1, r10       ; px
    s2r   r11, %p5
    mul   r12, r10, r11
    s2r   r13, %p3
    add   r12, r12, r13      ; cx
    mul   r13, r9, r11
    s2r   r14, %p4
    add   r13, r13, r14      ; cy
    mov   r2, r0             ; zx
    mov   r3, r0             ; zy
    mov   r5, r0             ; iterations
    s2r   r6, %p6
    li    r15, 0x40000       ; 4.0
loop:
    mulq  r7, r2, r2         ; zx^2
    mulq  r8, r3, r3         ; zy^2
    add   r9, r7, r8
    slt   r10, r15, r9
    bnz   r10, done          ; escaped: |z|^2 > 4
    mulq  r10, r2, r3
    add   r10, r10, r10
    add   r3, r10, r13       ; zy = 2 zx zy + cy
    sub   r2, r7, r8
    add   r2, r2, r12        ; zx = zx^2 - zy^2 + cx
    addi  r5, r5, 1
    slt   r10, r5, r6
    bnz   r10, loop
done:
    s2r   r10, %p0
    add   r10, r10, r1
    st    [r10], r5
out:
    exit
