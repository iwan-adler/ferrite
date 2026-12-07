// One lane's integer ALU. Purely combinational.
`default_nettype none
`include "ferrite_isa.vh"

module ferrite_alu (
    input  wire [5:0]  op,
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire [31:0] simm,
    input  wire [31:0] zimm,
    input  wire [21:0] imm22,
    input  wire [31:0] special,
    output reg  [31:0] y
);
    wire signed [63:0] q = $signed(a) * $signed(b);
    always @* begin
        case (op)
            `OP_ADD:  y = a + b;
            `OP_SUB:  y = a - b;
            `OP_MUL:  y = a * b;
            `OP_MULQ: y = q[47:16];
            `OP_AND:  y = a & b;
            `OP_OR:   y = a | b;
            `OP_XOR:  y = a ^ b;
            `OP_SHL:  y = a << b[4:0];
            `OP_SHR:  y = a >> b[4:0];
            `OP_SRA:  y = $signed(a) >>> b[4:0];
            `OP_SLT:  y = {31'b0, $signed(a) < $signed(b)};
            `OP_SLTU: y = {31'b0, a < b};
            `OP_MIN:  y = ($signed(a) < $signed(b)) ? a : b;
            `OP_MAX:  y = ($signed(a) < $signed(b)) ? b : a;
            `OP_SEQ:  y = {31'b0, a == b};
            `OP_ADDI: y = a + simm;
            `OP_ANDI: y = a & zimm;
            `OP_ORI:  y = a | zimm;
            `OP_XORI: y = a ^ zimm;
            `OP_SHLI: y = a << simm[4:0];
            `OP_SHRI: y = a >> simm[4:0];
            `OP_SRAI: y = $signed(a) >>> simm[4:0];
            `OP_SLTI: y = {31'b0, $signed(a) < $signed(simm)};
            `OP_LUI:  y = {imm22, 10'b0};
            `OP_S2R:  y = special;
            default:  y = 32'b0;
        endcase
    end
endmodule
