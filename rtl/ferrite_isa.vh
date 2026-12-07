// ferrite instruction set. Every instruction is 32 bits:
//   R  op[31:26] rd[25:22] rs1[21:18] rs2[17:14]
//   I  op[31:26] rd[25:22] rs1[21:18]            imm[13:0]
//   M  op[31:26] rd[25:22] rs1[21:18] rs2[17:14] imm[13:0]   address = rs1 + imm (words)
//   B  op[31:26] rs [25:22] target[21:11] reconverge[10:0]
`ifndef FERRITE_ISA_VH
`define FERRITE_ISA_VH

`define OP_ADD   6'h00
`define OP_SUB   6'h01
`define OP_MUL   6'h02
`define OP_MULQ  6'h03   // signed Q16.16 multiply: (a * b) >> 16
`define OP_AND   6'h04
`define OP_OR    6'h05
`define OP_XOR   6'h06
`define OP_SHL   6'h07
`define OP_SHR   6'h08
`define OP_SRA   6'h09
`define OP_SLT   6'h0a
`define OP_SLTU  6'h0b
`define OP_MIN   6'h0c
`define OP_MAX   6'h0d
`define OP_SEQ   6'h0e

`define OP_ADDI  6'h10
`define OP_ANDI  6'h11
`define OP_ORI   6'h12
`define OP_XORI  6'h13
`define OP_SHLI  6'h14
`define OP_SHRI  6'h15
`define OP_SRAI  6'h16
`define OP_SLTI  6'h17
`define OP_LUI   6'h18   // rd = imm22 << 10
`define OP_S2R   6'h19   // rd = special register imm[3:0]

`define OP_LD    6'h20
`define OP_ST    6'h21
`define OP_LDS   6'h22
`define OP_STS   6'h23
`define OP_ATOM  6'h24   // rd = mem[a]; mem[a] += rs2

`define OP_BZ    6'h30
`define OP_BNZ   6'h31
`define OP_JMP   6'h32
`define OP_BAR   6'h33
`define OP_EXIT  6'h34
`define OP_NOP   6'h3f

`define IS_MEM(o)    (((o) & 6'h38) == 6'h20)
`define WRITES_RD(o) (((o) < 6'h20) || (o) == `OP_LD || (o) == `OP_LDS || (o) == `OP_ATOM)

`define SR_TID    4'd0
`define SR_NTID   4'd1
`define SR_CTAID  4'd2
`define SR_NCTAID 4'd3
`define SR_LANE   4'd4
`define SR_WARP   4'd5
`define SR_CORE   4'd6
`define SR_CLOCK  4'd7
// 8..15: kernel parameters p0..p7

`define MEM_READ  2'd0
`define MEM_WRITE 2'd1
`define MEM_ATOM  2'd2

`endif
