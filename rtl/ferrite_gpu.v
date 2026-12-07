// ferrite_gpu: CORES compute units, a block dispatcher and a memory arbiter.
//
// The host uploads a kernel, sets the launch registers and pulses `launch`.
// The dispatcher hands thread blocks 0..nctaid-1 to whichever core is idle;
// `done` rises when every block has finished. All cores share one memory port
// (128-bit lines, in-order responses tagged with the requesting core).
`default_nettype none
`include "ferrite_isa.vh"

module ferrite_gpu #(
    parameter CORES      = 2,
    parameter WARPS      = 4,
    parameter LANES      = 8,
    parameter DEPTH      = 8,
    parameter SMEM_WORDS = 1024,
    parameter INFLIGHT   = 16
) (
    input  wire         clk,
    input  wire         rst,
    // host
    input  wire         imem_we,
    input  wire [10:0]  imem_waddr,
    input  wire [31:0]  imem_wdata,
    input  wire [255:0] params,
    input  wire [10:0]  entry,
    input  wire [31:0]  nctaid,
    input  wire [31:0]  ntid,
    input  wire         launch,
    output reg          done,
    output reg  [31:0]  cycles,
    // memory
    output wire         mreq_valid,
    input  wire         mreq_ready,
    output wire [1:0]   mreq_op,
    output wire [29:0]  mreq_line,
    output wire [127:0] mreq_wdata,
    output wire [3:0]   mreq_wmask,
    output wire [3:0]   mreq_tag,
    input  wire         mresp_valid,
    input  wire [3:0]   mresp_tag,
    input  wire [127:0] mresp_data,
    // counters, summed over cores
    output reg  [31:0]  st_issued,
    output reg  [31:0]  st_lane_ops,
    output reg  [31:0]  st_idle_cycles,
    output reg  [31:0]  st_mem_tx,
    output reg  [31:0]  st_smem_cycles,
    output reg  [31:0]  st_divergent,
    output wire         err,
    output wire [CORES-1:0]   dbg_issue,
    output wire [CORES*4-1:0] dbg_warp
);
    // ------------------------------------------------------------ cores
    wire [CORES-1:0] idle, c_valid, c_err;
    reg  [CORES-1:0] start, grant;
    wire [1:0]   c_op    [0:CORES-1];
    wire [29:0]  c_line  [0:CORES-1];
    wire [127:0] c_wdata [0:CORES-1];
    wire [3:0]   c_wmask [0:CORES-1];
    wire [31:0]  s_iss [0:CORES-1], s_lane [0:CORES-1], s_idle [0:CORES-1],
                 s_tx  [0:CORES-1], s_smem [0:CORES-1], s_div  [0:CORES-1];
    reg  [31:0]  next_block;
    reg          running;
    reg  [CORES-1:0] started;   // cores started last cycle

    genvar c;
    generate
        for (c = 0; c < CORES; c = c + 1) begin : core
            ferrite_core #(.WARPS(WARPS), .LANES(LANES), .DEPTH(DEPTH),
                           .SMEM_WORDS(SMEM_WORDS), .INFLIGHT(INFLIGHT), .CORE_ID(c)) u (
                .clk(clk), .rst(rst),
                .imem_we(imem_we), .imem_waddr(imem_waddr), .imem_wdata(imem_wdata),
                .params(params), .clock_count(cycles),
                .start(start[c]), .entry(entry), .ctaid(next_block), .nctaid(nctaid), .ntid(ntid),
                .idle(idle[c]),
                .mreq_valid(c_valid[c]), .mreq_ready(grant[c]), .mreq_op(c_op[c]),
                .mreq_line(c_line[c]), .mreq_wdata(c_wdata[c]), .mreq_wmask(c_wmask[c]),
                .mresp_valid(mresp_valid && mresp_tag == c), .mresp_data(mresp_data),
                .st_issued(s_iss[c]), .st_lane_ops(s_lane[c]), .st_idle_cycles(s_idle[c]),
                .st_mem_tx(s_tx[c]), .st_smem_cycles(s_smem[c]), .st_divergent(s_div[c]),
                .err_stack(c_err[c]),
                .dbg_issue(dbg_issue[c]), .dbg_warp(dbg_warp[c*4 +: 4]));
        end
    endgenerate
    assign err = |c_err;

    // ------------------------------------------------------------ dispatcher
    // One block per cycle goes to the lowest-numbered idle core.
    integer i;
    always @* begin
        start = 0;
        if (running && next_block < nctaid)
            for (i = CORES - 1; i >= 0; i = i - 1)
                if (idle[i] && !started[i]) start = {{(CORES-1){1'b0}}, 1'b1} << i;
    end

    always @(posedge clk) begin
        if (rst) begin
            running <= 0; done <= 0; next_block <= 0; cycles <= 0; started <= 0;
        end else begin
            started <= start;
            if (launch) begin
                running <= 1; done <= 0; next_block <= 0; cycles <= 0;
            end else if (running) begin
                cycles <= cycles + 1;
                if (start != 0) next_block <= next_block + 1;
                if (next_block >= nctaid && &idle && started == 0 && start == 0) begin
                    running <= 0;
                    done <= 1;
                end
            end
        end
    end

    // ------------------------------------------------------------ memory arbiter (round robin)
    reg [3:0] rr, pick;
    reg       any;
    always @* begin
        any = 0; pick = 0; grant = 0;
        for (i = 1; i <= CORES; i = i + 1)
            if (!any && c_valid[(rr + i) % CORES]) begin
                any = 1;
                pick = (rr + i) % CORES;
            end
        if (any && mreq_ready) grant[pick] = 1'b1;
    end
    always @(posedge clk)
        if (rst) rr <= 0;
        else if (any && mreq_ready) rr <= pick;

    assign mreq_valid = any;
    assign mreq_op    = c_op[pick];
    assign mreq_line  = c_line[pick];
    assign mreq_wdata = c_wdata[pick];
    assign mreq_wmask = c_wmask[pick];
    assign mreq_tag   = pick;

    // ------------------------------------------------------------ counters
    always @* begin
        st_issued = 0; st_lane_ops = 0; st_idle_cycles = 0;
        st_mem_tx = 0; st_smem_cycles = 0; st_divergent = 0;
        for (i = 0; i < CORES; i = i + 1) begin
            st_issued      = st_issued      + s_iss[i];
            st_lane_ops    = st_lane_ops    + s_lane[i];
            st_idle_cycles = st_idle_cycles + s_idle[i];
            st_mem_tx      = st_mem_tx      + s_tx[i];
            st_smem_cycles = st_smem_cycles + s_smem[i];
            st_divergent   = st_divergent   + s_div[i];
        end
    end
endmodule
