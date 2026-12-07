; C = A x B with 8x8 tiles staged in shared memory (one 64-thread block per tile).
; p0 = A, p1 = B, p2 = C, p3 = n, p4 = log2 n, p5 = n / 8 (tiles per row)
; Shared memory: A tile at 0..63, B tile at 64..127.
    s2r   r1, %tid
    andi  r2, r1, 7          ; tx (column inside tile)
    shri  r3, r1, 3          ; ty (row inside tile)
    s2r   r4, %ctaid
    s2r   r5, %p5
    addi  r6, r5, -1
    and   r6, r4, r6         ; tile column
    s2r   r7, %p3            ; n
    ; ctaid / tiles-per-row: tiles per row is a power of two, log2 = p4 - 3
    s2r   r8, %p4
    addi  r8, r8, -3
    shr   r5, r4, r8         ; tile row
    shli  r5, r5, 3
    add   r5, r5, r3         ; row = tile_row*8 + ty
    shli  r6, r6, 3
    add   r6, r6, r2         ; col = tile_col*8 + tx
    mul   r9, r5, r7
    s2r   r10, %p0
    add   r9, r9, r10
    add   r9, r9, r2         ; &A[row][tx]
    mul   r10, r3, r7
    s2r   r11, %p1
    add   r10, r10, r11
    add   r10, r10, r6       ; &B[ty][col]
    shli  r11, r7, 3         ; 8 rows of B
    mov   r12, r0            ; acc
    s2r   r13, %p5           ; tiles to walk
tile:
    ld    r14, [r9]
    sts   [r1], r14          ; As[ty][tx]
    ld    r14, [r10]
    sts   [r1+64], r14       ; Bs[ty][tx]
    bar
    shli  r14, r3, 3         ; &As[ty][0]
    addi  r15, r2, 64        ; &Bs[0][tx]
    lds   r7, [r14]
    lds   r8, [r15]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+1]
    lds   r8, [r15+8]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+2]
    lds   r8, [r15+16]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+3]
    lds   r8, [r15+24]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+4]
    lds   r8, [r15+32]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+5]
    lds   r8, [r15+40]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+6]
    lds   r8, [r15+48]
    mul   r7, r7, r8
    add   r12, r12, r7
    lds   r7, [r14+7]
    lds   r8, [r15+56]
    mul   r7, r7, r8
    add   r12, r12, r7
    bar
    addi  r9, r9, 8          ; next tile of A (8 columns right)
    add   r10, r10, r11      ; next tile of B (8 rows down)
    addi  r13, r13, -1
    bnz   r13, tile
    s2r   r7, %p3
    mul   r14, r5, r7
    add   r14, r14, r6
    s2r   r7, %p2
    add   r14, r14, r7
    st    [r14], r12
    exit
