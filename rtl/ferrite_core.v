// ferrite_core: one SIMT compute unit.
//
// WARPS warps of LANES threads each. Every cycle the scheduler picks one ready
// warp (round robin) and issues its next instruction to all LANES lanes at once.
// Branch divergence is handled with a per-warp reconvergence stack. Loads and
// stores go to a load/store unit that coalesces global accesses into 4-word
// lines and serves shared memory from LANES banks; while a warp waits on
// memory, the other warps keep issuing.
`default_nettype none
`include "ferrite_isa.vh"

module ferrite_core #(
    parameter WARPS      = 4,
    parameter LANES      = 8,
    parameter DEPTH      = 8,      // reconvergence stack entries per warp
    parameter SMEM_WORDS = 1024,   // shared memory per core, in 32-bit words
    parameter INFLIGHT   = 16,     // line requests in flight per core (power of two)
    parameter CORE_ID    = 0
) (
    input  wire         clk,
    input  wire         rst,
    // kernel upload (broadcast to every core)
    input  wire         imem_we,
    input  wire [10:0]  imem_waddr,
    input  wire [31:0]  imem_wdata,
    // launch state
    input  wire [255:0] params,
    input  wire [31:0]  clock_count,
    input  wire         start,          // begin thread block `ctaid`
    input  wire [10:0]  entry,
    input  wire [31:0]  ctaid,
    input  wire [31:0]  nctaid,
    input  wire [31:0]  ntid,
    output wire         idle,
    // memory port: one 128-bit line per request, responses come back in order
    output reg          mreq_valid,
    input  wire         mreq_ready,
    output reg  [1:0]   mreq_op,
    output reg  [29:0]  mreq_line,
    output reg  [127:0] mreq_wdata,
    output reg  [3:0]   mreq_wmask,
    input  wire         mresp_valid,
    input  wire [127:0] mresp_data,
    // counters
    output reg  [31:0]  st_issued,
    output reg  [31:0]  st_lane_ops,
    output reg  [31:0]  st_idle_cycles,
    output reg  [31:0]  st_mem_tx,
    output reg  [31:0]  st_smem_cycles,
    output reg  [31:0]  st_divergent,
    output reg          err_stack,
    // which warp issued this cycle (for traces)
    output wire         dbg_issue,
    output wire [3:0]   dbg_warp
);
    localparam WB = (WARPS <= 2) ? 1 : (WARPS <= 4) ? 2 : (WARPS <= 8) ? 3 : 4;   // warp index bits
    localparam LB = (LANES <= 2) ? 1 : (LANES <= 4) ? 2 : (LANES <= 8) ? 3 : (LANES <= 16) ? 4 : 5;
    localparam SB = (DEPTH <= 2) ? 1 : (DEPTH <= 4) ? 2 : (DEPTH <= 8) ? 3 : 4;
    localparam BANK_WORDS = SMEM_WORDS / LANES;
    localparam [10:0] NO_RPC = 11'h7ff;

    // ------------------------------------------------------------ instruction memory
    reg [31:0] imem [0:2047];
    always @(posedge clk) if (imem_we) imem[imem_waddr] <= imem_wdata;

    // ------------------------------------------------------------ warp state
    reg [31:0]       my_ctaid;
    reg              active  [0:WARPS-1];
    reg              waiting [0:WARPS-1];   // blocked on the load/store unit
    reg              at_bar  [0:WARPS-1];
    reg [SB:0]       sp      [0:WARPS-1];   // stack depth, 0 = warp finished
    reg [10:0]       stk_pc   [0:WARPS*DEPTH-1];
    reg [LANES-1:0]  stk_mask [0:WARPS*DEPTH-1];
    reg [10:0]       stk_rpc  [0:WARPS*DEPTH-1];

    // top of each warp's stack
    reg [10:0]      tos_pc   [0:WARPS-1];
    reg [LANES-1:0] tos_mask [0:WARPS-1];
    reg [10:0]      tos_rpc  [0:WARPS-1];
    reg [WARPS-1:0] ready;
    reg [WARPS-1:0] must_pop;

    // ------------------------------------------------------------ load/store unit state
    reg              lsu_busy;
    reg [5:0]        lsu_op;
    reg [WB-1:0]     lsu_warp;
    reg [3:0]        lsu_rd;
    reg [LANES-1:0]  lsu_todo;
    reg [31:0]       lsu_addr [0:LANES-1];
    reg [31:0]       lsu_data [0:LANES-1];
    wire             lsu_shared = (lsu_op == `OP_LDS) || (lsu_op == `OP_STS);
    reg [LANES-1:0]  lsu_wb_mask;           // lanes written by the LSU this cycle
    reg [31:0]       lsu_wb_data [0:LANES-1];
    reg [WB-1:0]     lsu_wb_warp;
    reg [3:0]        lsu_wb_rd;

    // Requests in flight. Once an instruction's last line request is sent the
    // front of the LSU takes the next memory instruction (from any warp), so
    // up to INFLIGHT lines from different warps overlap their latency.
    localparam IB = $clog2(INFLIGHT);
    reg [LANES-1:0]   q_mask [0:INFLIGHT-1];
    reg [WB-1:0]      q_warp [0:INFLIGHT-1];
    reg [3:0]         q_rd   [0:INFLIGHT-1];
    reg [2*LANES-1:0] q_offs [0:INFLIGHT-1];
    reg               q_last [0:INFLIGHT-1];
    reg [IB:0]        q_head, q_tail;
    wire [IB:0]       q_used  = q_tail - q_head;
    wire              q_full  = q_used[IB];
    wire              q_empty = q_tail == q_head;
    wire [IB-1:0]     qh = q_head[IB-1:0];
    wire [IB-1:0]     qt = q_tail[IB-1:0];

    integer i, k;
    always @* begin
        for (i = 0; i < WARPS; i = i + 1) begin
            tos_pc[i]   = stk_pc  [i*DEPTH + ((sp[i] == 0) ? 0 : sp[i] - 1)];
            tos_mask[i] = stk_mask[i*DEPTH + ((sp[i] == 0) ? 0 : sp[i] - 1)];
            tos_rpc[i]  = stk_rpc [i*DEPTH + ((sp[i] == 0) ? 0 : sp[i] - 1)];
            must_pop[i] = (tos_mask[i] == 0) || (tos_pc[i] == tos_rpc[i]);
            ready[i]    = active[i] && !waiting[i] && !at_bar[i] &&
                          (must_pop[i] || !`IS_MEM(imem[tos_pc[i]][31:26]) || !lsu_busy);
        end
    end

    // ------------------------------------------------------------ round-robin scheduler
    reg [WB-1:0] last, sel;
    reg          issue;
    always @* begin
        issue = 1'b0;
        sel   = 0;
        for (k = 1; k <= WARPS; k = k + 1)
            if (!issue && ready[(last + k) % WARPS] && lsu_wb_mask == 0) begin
                issue = 1'b1;
                sel   = (last + k) % WARPS;
            end
    end

    // ------------------------------------------------------------ decode
    wire [31:0]      ins    = imem[tos_pc[sel]];
    wire [5:0]       op     = ins[31:26];
    wire [3:0]       rd     = ins[25:22];
    wire [3:0]       rs1    = ins[21:18];
    wire [3:0]       rs2    = ins[17:14];
    wire [31:0]      simm   = {{18{ins[13]}}, ins[13:0]};
    wire [31:0]      zimm   = {18'b0, ins[13:0]};
    wire [10:0]      target = ins[21:11];
    wire [10:0]      rpc    = ins[10:0];
    wire [10:0]      pc     = tos_pc[sel];
    wire [LANES-1:0] mask   = tos_mask[sel];
    wire [SB:0]      top    = sp[sel] - 1;
    wire             do_pop = issue && must_pop[sel];
    wire             do_ins = issue && !must_pop[sel];
    wire             writes = `WRITES_RD(op) && rd != 0;
    assign dbg_issue = do_ins;
    assign dbg_warp  = {{(4-WB){1'b0}}, sel};

    // ------------------------------------------------------------ lanes: registers + ALU
    wire [31:0] rv1 [0:LANES-1];
    wire [31:0] rv2 [0:LANES-1];
    wire [31:0] res [0:LANES-1];
    wire [LANES-1:0] cond;

    genvar l;
    generate
        for (l = 0; l < LANES; l = l + 1) begin : lane
            reg [31:0] rf [0:WARPS*16-1];
            assign rv1[l] = (rs1 == 0) ? 32'd0 : rf[{sel, rs1}];
            assign rv2[l] = (rs2 == 0) ? 32'd0 : rf[{sel, rs2}];
            // branches test the register in the rd field
            wire [31:0] rvc = (rd == 0) ? 32'd0 : rf[{sel, rd}];
            assign cond[l] = (op == `OP_BNZ) ? (rvc != 0) : (rvc == 0);

            reg [31:0] special;
            always @* begin
                case (ins[3:0])
                    `SR_TID:    special = sel * LANES + l;
                    `SR_NTID:   special = ntid;
                    `SR_CTAID:  special = my_ctaid;
                    `SR_NCTAID: special = nctaid;
                    `SR_LANE:   special = l;
                    `SR_WARP:   special = {{(32-WB){1'b0}}, sel};
                    `SR_CORE:   special = CORE_ID;
                    `SR_CLOCK:  special = clock_count;
                    default:    special = params[ins[2:0]*32 +: 32];
                endcase
            end

            ferrite_alu alu (.op(op), .a(rv1[l]), .b(rv2[l]), .simm(simm), .zimm(zimm),
                             .imm22(ins[21:0]), .special(special), .y(res[l]));

            always @(posedge clk) begin
                if (lsu_wb_mask[l])
                    rf[{lsu_wb_warp, lsu_wb_rd}] <= lsu_wb_data[l];
                else if (do_ins && writes && mask[l])
                    rf[{sel, rd}] <= res[l];
            end
        end
    endgenerate

    // ------------------------------------------------------------ shared memory: LANES banks
    // Bank b serves the lowest pending lane that maps to it; every pending lane
    // asking for the same word is served in the same cycle (broadcast). Lanes
    // that want a different word in an already-claimed bank wait: a bank conflict.
    reg  [LB-1:0]   bank_lane [0:LANES-1];
    reg  [LANES-1:0] bank_used;
    reg  [LANES-1:0] smem_served;
    wire [31:0]     bank_rdata [0:LANES-1];
    // the shared-memory path waits while a global response is using the register write port
    wire [LANES-1:0] smem_go = (lsu_busy && lsu_shared && !mresp_valid) ? lsu_todo : {LANES{1'b0}};

    always @* begin
        bank_used = 0;
        for (i = 0; i < LANES; i = i + 1) bank_lane[i] = 0;
        for (i = LANES - 1; i >= 0; i = i - 1)
            if (smem_go[i]) begin
                bank_lane[lsu_addr[i][LB-1:0]] = i;
                bank_used[lsu_addr[i][LB-1:0]] = 1'b1;
            end
        for (i = 0; i < LANES; i = i + 1)
            smem_served[i] = smem_go[i] &&
                (lsu_addr[i][$clog2(SMEM_WORDS)-1:0] == lsu_addr[bank_lane[lsu_addr[i][LB-1:0]]][$clog2(SMEM_WORDS)-1:0]);
    end

    genvar b;
    generate
        for (b = 0; b < LANES; b = b + 1) begin : bank
            reg [31:0] mem [0:BANK_WORDS-1];
            wire [$clog2(BANK_WORDS)-1:0] a = lsu_addr[bank_lane[b]][$clog2(SMEM_WORDS)-1:LB];
            assign bank_rdata[b] = mem[a];
            always @(posedge clk)
                if (bank_used[b] && lsu_op == `OP_STS) mem[a] <= lsu_data[bank_lane[b]];
        end
    endgenerate

    // ------------------------------------------------------------ global memory requests
    // Coalescing: take the lowest pending lane, and send one request for its
    // 4-word line covering every pending lane that falls in the same line.
    reg [LB-1:0]    first;
    reg [LANES-1:0] group;
    always @* begin
        first = 0;
        for (i = LANES - 1; i >= 0; i = i - 1) if (lsu_todo[i]) first = i;
        group = 0;
        for (i = 0; i < LANES; i = i + 1)
            if (lsu_todo[i] && lsu_addr[i][31:2] == lsu_addr[first][31:2])
                group[i] = (lsu_op != `OP_ATOM) || (i == first);   // atomics are never merged
        mreq_valid = lsu_busy && !lsu_shared && lsu_todo != 0 && !q_full;
        mreq_op    = (lsu_op == `OP_ST) ? `MEM_WRITE : (lsu_op == `OP_ATOM) ? `MEM_ATOM : `MEM_READ;
        mreq_line  = lsu_addr[first][31:2];
        mreq_wdata = 0;
        mreq_wmask = 0;
        for (i = 0; i < LANES; i = i + 1)
            if (group[i]) begin
                mreq_wdata[lsu_addr[i][1:0]*32 +: 32] = lsu_data[i];
                mreq_wmask[lsu_addr[i][1:0]] = 1'b1;
            end
    end

    // register writes coming out of the LSU this cycle: a global response, or shared-memory loads
    always @* begin
        lsu_wb_mask = 0;
        lsu_wb_warp = lsu_warp;
        lsu_wb_rd   = lsu_rd;
        for (i = 0; i < LANES; i = i + 1) lsu_wb_data[i] = 0;
        if (mresp_valid) begin
            lsu_wb_mask = (q_rd[qh] == 0) ? {LANES{1'b0}} : q_mask[qh];
            lsu_wb_warp = q_warp[qh];
            lsu_wb_rd   = q_rd[qh];
            for (i = 0; i < LANES; i = i + 1) lsu_wb_data[i] = mresp_data[q_offs[qh][2*i +: 2]*32 +: 32];
        end else if (lsu_busy && lsu_op == `OP_LDS && lsu_rd != 0) begin
            lsu_wb_mask = smem_served;
            for (i = 0; i < LANES; i = i + 1) lsu_wb_data[i] = bank_rdata[lsu_addr[i][LB-1:0]];
        end
    end

    wire smem_done = lsu_busy && lsu_shared && !mresp_valid && (lsu_todo & ~smem_served) == 0;
    wire last_send = mreq_valid && mreq_ready && (lsu_todo & ~group) == 0;

    // ------------------------------------------------------------ branch outcome
    wire [LANES-1:0] taken     = mask & cond;
    wire [LANES-1:0] not_taken = mask & ~cond;
    wire             divergent = (taken != 0) && (not_taken != 0);

    reg any_active;
    always @* begin
        any_active = 1'b0;
        for (i = 0; i < WARPS; i = i + 1) any_active = any_active | active[i];
    end
    assign idle = !any_active && !lsu_busy && q_empty;

    reg all_at_bar;
    always @* begin
        all_at_bar = 1'b1;
        for (i = 0; i < WARPS; i = i + 1) if (active[i] && !at_bar[i]) all_at_bar = 1'b0;
    end

    function [LB:0] popcount(input [LANES-1:0] m);
        integer j;
        begin
            popcount = 0;
            for (j = 0; j < LANES; j = j + 1) popcount = popcount + m[j];
        end
    endfunction

    // ------------------------------------------------------------ state update
    integer w, e, n;
    always @(posedge clk) begin
        if (rst) begin
            for (w = 0; w < WARPS; w = w + 1) begin
                active[w] <= 0; waiting[w] <= 0; at_bar[w] <= 0; sp[w] <= 0;
            end
            last <= 0; lsu_busy <= 0; lsu_todo <= 0; q_head <= 0; q_tail <= 0;
            st_issued <= 0; st_lane_ops <= 0; st_idle_cycles <= 0; st_mem_tx <= 0;
            st_smem_cycles <= 0; st_divergent <= 0; err_stack <= 0;
        end else begin
            // launch a thread block: one warp per LANES threads, last one partial
            if (start) begin
                my_ctaid <= ctaid;
                for (w = 0; w < WARPS; w = w + 1) begin
                    n = ntid - w * LANES;
                    active[w]  <= n > 0;
                    waiting[w] <= 0;
                    at_bar[w]  <= 0;
                    sp[w]      <= (n > 0) ? 1 : 0;
                    stk_pc[w*DEPTH]   <= entry;
                    stk_rpc[w*DEPTH]  <= NO_RPC;
                    stk_mask[w*DEPTH] <= (n >= LANES) ? {LANES{1'b1}} : (n > 0) ? ((1 << n) - 1) : 0;
                end
            end

            if (!issue && any_active) st_idle_cycles <= st_idle_cycles + 1;

            if (do_pop) begin
                last <= sel;
                sp[sel] <= sp[sel] - 1;
                if (sp[sel] == 1) active[sel] <= 0;
            end

            if (do_ins) begin
                last <= sel;
                st_issued   <= st_issued + 1;
                st_lane_ops <= st_lane_ops + popcount(mask);
                stk_pc[sel*DEPTH + top] <= pc + 1;

                case (op)
                    `OP_JMP: stk_pc[sel*DEPTH + top] <= target;
                    `OP_BZ, `OP_BNZ: begin
                        if (taken == 0) begin
                            // everyone falls through
                        end else if (not_taken == 0) begin
                            stk_pc[sel*DEPTH + top] <= target;
                        end else begin
                            // Divergence. If this stack entry already waits at the same
                            // reconvergence point, the two halves replace it; otherwise it
                            // parks at rpc and both halves are pushed above it. A half
                            // that starts at rpc is already done and is not pushed.
                            st_divergent <= st_divergent + 1;
                            if (tos_rpc[sel] == rpc) begin
                                if (pc + 1 != rpc && target != rpc) begin
                                    stk_pc  [sel*DEPTH + top]     <= pc + 1;
                                    stk_mask[sel*DEPTH + top]     <= not_taken;
                                    stk_pc  [sel*DEPTH + top + 1] <= target;
                                    stk_mask[sel*DEPTH + top + 1] <= taken;
                                    stk_rpc [sel*DEPTH + top + 1] <= rpc;
                                    sp[sel] <= sp[sel] + 1;
                                    if (sp[sel] == DEPTH) err_stack <= 1;
                                end else if (pc + 1 != rpc) begin
                                    stk_mask[sel*DEPTH + top] <= not_taken;
                                end else begin
                                    stk_pc  [sel*DEPTH + top] <= target;
                                    stk_mask[sel*DEPTH + top] <= taken;
                                end
                            end else begin
                                stk_pc[sel*DEPTH + top] <= rpc;
                                if (pc + 1 != rpc && target != rpc) begin
                                    stk_pc  [sel*DEPTH + top + 1] <= pc + 1;
                                    stk_mask[sel*DEPTH + top + 1] <= not_taken;
                                    stk_rpc [sel*DEPTH + top + 1] <= rpc;
                                    stk_pc  [sel*DEPTH + top + 2] <= target;
                                    stk_mask[sel*DEPTH + top + 2] <= taken;
                                    stk_rpc [sel*DEPTH + top + 2] <= rpc;
                                    sp[sel] <= sp[sel] + 2;
                                    if (sp[sel] + 2 > DEPTH) err_stack <= 1;
                                end else begin
                                    stk_pc  [sel*DEPTH + top + 1] <= (pc + 1 != rpc) ? pc + 1 : target;
                                    stk_mask[sel*DEPTH + top + 1] <= (pc + 1 != rpc) ? not_taken : taken;
                                    stk_rpc [sel*DEPTH + top + 1] <= rpc;
                                    sp[sel] <= sp[sel] + 1;
                                    if (sp[sel] + 1 > DEPTH) err_stack <= 1;
                                end
                            end
                        end
                    end
                    `OP_EXIT: begin
                        // the exiting lanes leave every entry of this warp's stack
                        for (e = 0; e < DEPTH; e = e + 1)
                            stk_mask[sel*DEPTH + e] <= stk_mask[sel*DEPTH + e] & ~mask;
                    end
                    `OP_BAR: at_bar[sel] <= 1;
                    default: ;
                endcase

                if (`IS_MEM(op)) begin
                    waiting[sel] <= 1;
                    lsu_busy <= 1;
                    lsu_op   <= op;
                    lsu_warp <= sel;
                    lsu_rd   <= (op == `OP_ST || op == `OP_STS) ? 4'd0 : rd;
                    lsu_todo <= mask;
                    for (i = 0; i < LANES; i = i + 1) begin
                        lsu_addr[i] <= rv1[i] + simm;
                        lsu_data[i] <= rv2[i];
                    end
                end
            end

            // barrier release once every live warp has arrived
            if (any_active && all_at_bar)
                for (w = 0; w < WARPS; w = w + 1) at_bar[w] <= 0;

            // load/store unit progress
            if (lsu_busy && lsu_shared && !mresp_valid) begin
                lsu_todo <= lsu_todo & ~smem_served;
                st_smem_cycles <= st_smem_cycles + 1;
            end
            if (smem_done) begin
                lsu_busy <= 0;
                waiting[lsu_warp] <= 0;
            end
            if (mreq_valid && mreq_ready) begin
                lsu_todo <= lsu_todo & ~group;
                q_mask[qt] <= group;
                q_warp[qt] <= lsu_warp;
                q_rd[qt]   <= lsu_rd;
                q_last[qt] <= last_send;
                for (i = 0; i < LANES; i = i + 1) q_offs[qt][2*i +: 2] <= lsu_addr[i][1:0];
                q_tail <= q_tail + 1;
                st_mem_tx <= st_mem_tx + 1;
                if (last_send) lsu_busy <= 0;     // front is free; the warp still waits for its data
            end
            if (mresp_valid) begin
                q_head <= q_head + 1;
                if (q_last[qh]) waiting[q_warp[qh]] <= 0;
            end
        end
    end
endmodule
