`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// SDRAM controller for the decode engine (llm_engine.sv): long streams.
//
// The engine reads its weights and caches as long runs of consecutive words
// and writes each position's keys and values as short runs. So this does two
// things, one at a time, and does them at one word a cycle:
//
//   read  rd_len words from rd_addr, delivered in order on rd_valid/rd_data
//   write wr_len words to wr_addr; wr_next says the word on wr_data/wr_be
//         was taken, and the next one is wanted on the following cycle
//
// Bursts of 4, one READ (or WRITE) every 4 cycles. The address is
// {row, bank, column} (21 bits of 32-bit words), so consecutive 1 KB blocks
// sit in different banks: the next row is opened under the last burst of
// this one, and a run crosses rows without a gap. A run may start and end
// anywhere: words outside it are dropped (reads) or masked (writes).
//
// Refresh. A refresh is owed every T_REFI cycles. Owed refreshes are done
// whenever nothing runs; a run pauses for them only when 8 are owed (the
// most an SDRAM may postpone), and then does all 8 at once.
//
// Timing in cycles of this clock, for the part at the chosen clock; the
// defaults are a -6/-7 SDR SDRAM at 108 MHz with CAS latency 3. Read data
// of a READ driven at edge E is sampled at E + CL + beat (+ CAP): the SDRAM
// runs on the inverted clock (see sdram_ctrl.sv), and the board's pin timing
// is not modelled here.
// ============================================================================
module llm_sdram #(
    parameter CL     = 3,
    parameter CAP    = 0,                // extra cycles before read data is sampled
    parameter T_RCD  = 3,
    parameter T_RP   = 3,
    parameter T_WR   = 2,
    parameter T_RFC  = 8,
    parameter T_MRD  = 2,
    parameter T_REFI = 1500,             // < 15.6 us
    parameter INIT_CYCLES = 21600        // 200 us
    // T_RCD <= 3: the next row is opened in slot 1 for the READ in slot 0 of the next burst
) (
    input  wire        clk,
    input  wire        reset,
    output wire        init_done,
    output wire        busy,             // a run is starting or going on

    input  wire        rd_go,
    input  wire [20:0] rd_addr,
    input  wire [18:0] rd_len,
    output reg         rd_valid,
    output reg  [31:0] rd_data,

    input  wire        wr_go,
    input  wire [20:0] wr_addr,
    input  wire [18:0] wr_len,
    output wire        wr_next,
    input  wire [31:0] wr_data,
    input  wire [3:0]  wr_be,

    output wire        sdram_cke,
    output wire        sdram_cs_n,
    output wire        sdram_ras_n,
    output wire        sdram_cas_n,
    output wire        sdram_we_n,
    output reg  [1:0]  sdram_ba,
    output reg  [10:0] sdram_addr,
    output reg  [3:0]  sdram_dqm,
    inout  wire [31:0] sdram_dq
);
    localparam C_NOP = 4'b0111, C_ACT = 4'b0011, C_READ = 4'b0101, C_WRITE = 4'b0100,
               C_PRE = 4'b0010, C_REF = 4'b0001, C_MRS = 4'b0000;
    reg [3:0]  cmd;
    reg [31:0] dq_out;
    reg        dq_oe;
    assign {sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n} = cmd;
    assign sdram_cke = 1'b1;
    assign sdram_dq  = dq_oe ? dq_out : 32'bz;

    localparam S_INIT = 3'd0, S_IDLE = 3'd1, S_WAIT = 3'd2, S_RUN = 3'd3, S_DRAIN = 3'd4, S_REF = 3'd5;
    (* fsm_encoding = "one-hot" *)       // (yosys keeps it binary otherwise)
    reg [2:0]  state;
    reg [4:0]  cnt;                      // cycles in this state (stops at 31: every wait below is 31 or less)
    reg        cnt_clr;                  // the state started a cycle ago: cnt reads 0 (cnt_v), and is 1 next
    wire [4:0] cnt_v = cnt_clr ? 5'd0 : cnt;
    // cnt_v >= T for each wait T (1..31), without a compare in the cycle: cnt_v only steps by one
    // (stopping at 31) or starts again at 0 (cnt_clr), so cnt_v >= T is !cnt_clr and last cycle's
    // cnt_v >= T - 1
    reg  ge_rp_r, ge_rfc_r, ge_mrd_r, ge_rcd_r, ge_wr_r, ge_rd_r, ge_rfc1_r;
    always @(posedge clk) begin
        ge_rp_r  <= cnt_v >= T_RP - 1;           ge_rfc_r <= cnt_v >= T_RFC - 1;     ge_mrd_r <= cnt_v >= T_MRD - 1;
        ge_rcd_r <= cnt_v >= T_RCD - 2;          ge_wr_r  <= cnt_v >= T_WR + T_RP - 1;
        ge_rd_r  <= cnt_v >= CL + CAP + T_RP - 1; ge_rfc1_r <= cnt_v >= T_RFC - 2;
    end
    wire ge_rp = ge_rp_r && !cnt_clr, ge_rfc = ge_rfc_r && !cnt_clr, ge_mrd = ge_mrd_r && !cnt_clr;
    wire ge_rcd1 = ge_rcd_r && !cnt_clr;                                   // cnt_v >= T_RCD - 1
    wire ge_drain = (we_run ? ge_wr_r : ge_rd_r) && !cnt_clr;              // cnt_v >= drain_n
    wire ge_rfc1 = ge_rfc1_r && !cnt_clr;                                  // cnt_v >= T_RFC - 1
`ifndef SYNTH
    // the controller's own checks (the testbenches fail on any)
    integer check_errors = 0;
    always @(posedge clk) if (!reset && (ge_rp != (cnt_v >= T_RP) || ge_rfc != (cnt_v >= T_RFC) || ge_mrd != (cnt_v >= T_MRD)
                                         || ge_rcd1 != (cnt_v >= T_RCD - 1) || ge_rfc1 != (cnt_v >= T_RFC - 1)
                                         || ge_drain != (cnt_v >= (we_run ? T_WR + T_RP : CL + CAP + T_RP))))
    begin $error("llm_sdram: a wait's flag differs from its compare"); check_errors <= check_errors + 1; end
`endif
    reg [15:0] init_cnt;                 // power-up's 200 us
    reg        init_wait;                // init_cnt has reached INIT_CYCLES
    reg        ref_tick;                 // a refresh falls due in this cycle (ref_cnt at T_REFI - 1)
    reg [3:0]  init_step;
    reg [10:0] ref_cnt;                  // cycles toward the next owed refresh
    reg [3:0]  owed;                     // refreshes owed (at most 8)
    reg [3:0]  ref_left;                 // refreshes still to do in S_REF
    reg        resume;                   // S_REF interrupted a run: open its row again after
    assign init_done = (state != S_INIT);
    // The engine pulses rd_go/wr_go a cycle after it saw busy low; in that cycle this
    // may have started a refresh. A request that comes outside S_IDLE is held, and runs
    // at the next S_IDLE, before any owed refresh.
    reg        pend, pend_we;
    reg [20:0] pend_a;
    reg [18:0] pend_n;
    wire       go_now = rd_go || wr_go;
    // every request waits a cycle in pend: S_IDLE takes it from registers
    wire       req    = pend;
    wire       req_we = pend_we;
    wire [20:0] req_a = pend_a;
    wire [18:0] req_n = pend_n;
    assign busy = (state != S_IDLE) || go_now || pend;

    // the run
    reg        we_run;                   // writing
    reg [20:0] ptr;                      // next burst (4-aligned)
    reg [20:0] first, last;              // words [first, last] are the run's
    reg [1:0]  slot;                     // cycle within a burst
    reg        open;                     // ptr's row is open (or being opened)
    reg        more;                     // another burst after the one at ptr
    wire [20:0] nxt = ptr + 21'd4;
    wire       row_end = &ptr[7:2];       // the burst at ptr is the last of its row
    // the burst at ptr is the run's last, and the next burst's words: registered (ptr changes at
    // slot 0, last in S_WAIT's first cycle; both are read at the next slot 0, 3 or more cycles on)
    reg        last_burst;
    reg [3:0]  bmask_nx;
    reg [20:0] nxt_r;

    // write data: beat k of the burst at ptr goes out k cycles after its WRITE.
    // wr_next: the word on wr_data is taken in this cycle (the WRITE's own beat,
    // or one of the 3 after it), if the run has that word at all.
    reg [1:0]  wbeat;
    reg        wactive;
    reg [20:0] wword;                    // the word of the beat after this cycle's
    // which words of a burst are the run's, worked out when the burst's address is set: wr_next is
    // then a register or two deep (the engine's next read address depends on it)
    function automatic [3:0] in_run(input [20:0] a, input [20:0] f, input [20:0] l);
        integer k;
        begin
            for (k = 0; k < 4; k = k + 1)
                in_run[k] = (a[20:2] > f[20:2] || (a[20:2] == f[20:2] && k >= f[1:0]))
                         && (a[20:2] < l[20:2] || (a[20:2] == l[20:2] && k <= l[1:0]));
        end
    endfunction
    reg [3:0]  bmask, wmask;             // the burst at ptr's words; the one being written's
    reg [3:0]  bmask_pre;                // in_run(ptr, first, last), a cycle late (valid in S_WAIT's last cycle)
    reg [18:0] run_n;                    // the run's length; last is worked out from it in S_WAIT
    always @(posedge clk) begin
        bmask_pre <= in_run(ptr, first, last);
        nxt_r     <= nxt;
        bmask_nx  <= in_run(nxt_r, first, last);              // (2 cycles after ptr: slot 0 is 3 or more on)
        last_burst <= (ptr[20:2] == last[20:2]);
    end
    wire       w_beat0 = (state == S_RUN) && (slot == 2'd0) && we_run && bmask[0];
    // the ends of the waits, and the refreshes paid: one where a REF goes out
    wire [4:0] drain_n    = we_run ? T_WR + T_RP : CL + CAP + T_RP;
    wire       idle_ref   = (state == S_IDLE) && !req && (owed != 4'd0) && ge_rp;
    wire       drain_done = (state == S_DRAIN) && ge_drain;
    wire       ref_done   = (state == S_REF) && ge_rfc1;
    wire       ref_pay    = idle_ref || (drain_done && owed == 4'd8) || (ref_done && ref_left != 4'd0);
    // wr_next is a register: the same function of the state as w_beat0 || (wactive && wmask[wbeat]),
    // worked out a cycle ahead (checked against that in simulation), so the engine's and the
    // loader's next read address are a LUT or two after a register
    reg        wr_next_r;
    assign wr_next = wr_next_r;
`ifndef SYNTH
    always @(posedge clk) if (!reset && state != S_INIT && wr_next_r != (w_beat0 || (wactive && wmask[wbeat]))) begin
        $error("llm_sdram: wr_next predicted wrong"); check_errors <= check_errors + 1;
    end
`endif
    // the scheme needs S_WAIT to last 3 cycles or more (last, then bmask_pre, then the first beat)
    generate if (T_RCD < 3) begin : t_rcd_check
        initial $error("llm_sdram: T_RCD must be 3 or more");
    end endgenerate
    // cnt stops at 31, init_cnt has 16 bits, ref_tick looks 2 cycles ahead
    generate if (T_RFC > 31 || T_RP > 31 || T_MRD > 31 || T_RCD > 31 || T_WR + T_RP > 31 || CL + CAP + T_RP > 31
                 || T_RP < 1 || T_MRD < 1 || T_RFC < 2 || T_WR + T_RP < 1
                 || INIT_CYCLES > 65535 || T_REFI < 3 || T_REFI > 2047) begin : wait_check
        initial $error("llm_sdram: a wait does not fit its counter");
    end endgenerate

    // The command's address and bank, every cycle, from the state alone: the SDRAM reads them
    // only with a command, and each state's commands take one address (S_INIT: PRECHARGE ALL's
    // A10, then LOAD MODE's mode; S_IDLE: ACTIVE's row and bank (a REFRESH reads none); S_RUN:
    // slot 0 the READ or WRITE, A10 its auto-precharge, slot 1 the next row's ACTIVE; S_REF:
    // ACTIVE again, for a run it paused)
    always @(posedge clk) begin
        if (reset) begin sdram_ba <= 2'd0; sdram_addr <= 11'd0; end
        else case (state)
            S_INIT:  begin sdram_ba <= 2'd0; sdram_addr <= (init_step == 4'd3) ? {4'b0000, CL[2:0], 1'b0, 3'b010} : 11'h400; end
            S_IDLE:  begin sdram_ba <= req_a[9:8]; sdram_addr <= req_a[20:10]; end
            S_RUN:   begin
                sdram_ba <= ptr[9:8];
                sdram_addr <= (slot == 2'd0) ? {row_end || last_burst || owed == 4'd8, 2'b00, ptr[7:0]} : ptr[20:10];
            end
            S_REF:   begin sdram_ba <= ptr[9:8]; sdram_addr <= ptr[20:10]; end
            default: ;
        endcase
    end

    // read capture: beat k of a READ driven at edge E is sampled at E + CL + CAP + k.
    // It is marked at index CL + CAP - 1 + k when the READ goes out, and sampled
    // when it reaches index 0.
    localparam PIPE = CL + CAP + 3;
    reg [PIPE-1:0] rp_v;                 // a beat arrives in i cycles: bit i
    integer i;

    always @(posedge clk) begin
        if (reset) begin
            state <= S_INIT; cnt <= 5'd0; cnt_clr <= 1'b1; init_step <= 4'd0;   // (cnt_v 0, then 1, 2, ...)
            init_cnt <= 16'd0; init_wait <= (INIT_CYCLES == 0); ref_tick <= 1'b0;
            cmd <= C_NOP; dq_oe <= 1'b0; sdram_dqm <= 4'b1111;
            ref_cnt <= 11'd0; owed <= 4'd0; ref_left <= 4'd0; resume <= 1'b0;
            we_run <= 1'b0; ptr <= 21'd0; first <= 21'd0; last <= 21'd0; slot <= 2'd0; open <= 1'b0; more <= 1'b0;
            wbeat <= 2'd0; wactive <= 1'b0; wword <= 21'd0; wr_next_r <= 1'b0;
            rp_v <= {PIPE{1'b0}}; rd_valid <= 1'b0; pend <= 1'b0;
        end else begin
            cmd <= C_NOP;
            cnt_clr <= 1'b0;
            cnt <= cnt_clr ? 5'd1 : (cnt == 5'd31) ? cnt : cnt + 5'd1;
            if (!init_wait) begin
                init_cnt <= init_cnt + 16'd1;
                if ({1'b0, init_cnt} + 17'd1 >= INIT_CYCLES) init_wait <= 1'b1;
            end
            // a refresh falls due every T_REFI cycles; owed counts them (paid below)
            ref_tick <= (state != S_INIT) && (ref_cnt == T_REFI - 2);
            if (state != S_INIT) ref_cnt <= ref_tick ? 11'd0 : ref_cnt + 11'd1;
            case ({ref_tick, ref_pay})
                2'b10: if (owed != 4'd8) owed <= owed + 4'd1;
                2'b01: owed <= owed - 4'd1;
                default: ;                   // (both: one falls due as one is paid)
            endcase

            // ---- read data
            rd_valid <= 1'b0;
            if (rp_v[0]) begin                             // (only the run's words are marked)
                rd_valid <= 1'b1;
                rd_data  <= sdram_dq;
            end
            rp_v <= rp_v >> 1;

            // ---- wr_next for the next cycle: S_WAIT's last cycle (beat 0 of the first burst),
            // slot 3 before another burst (its beat 0), slot 0 (beat 1), beats 1 and 2 (beats 2, 3)
            wr_next_r <= (state == S_WAIT && ge_rcd1 && we_run && bmask_pre[0])
                      || (state == S_RUN && slot == 2'd3 && more && we_run && bmask[0])
                      || (state == S_RUN && slot == 2'd0 && we_run && bmask[1])
                      || (wactive && wbeat == 2'd1 && wmask[2])
                      || (wactive && wbeat == 2'd2 && wmask[3]);
            // ---- the data bus: a write beat's word and byte mask in the cycle wr_next takes it,
            // all bytes masked between a write run's beats, and none masked otherwise: a read's
            // data comes out only where DQM was low two clocks before
            dq_out    <= wr_next_r ? wr_data : 32'd0;
            sdram_dqm <= wr_next_r ? ~wr_be : (we_run ? 4'b1111 : 4'b0000);
            // ---- write beats after a WRITE
            if (wactive) begin
                wword <= wword + 21'd1;
                wbeat <= wbeat + 2'd1;
                if (wbeat == 2'd3) wactive <= 1'b0;
            end

            case (state)
                S_INIT: begin
                    // 200 us, PRECHARGE ALL, 2 x AUTO REFRESH, LOAD MODE
                    if (init_step == 4'd0 && init_wait) begin
                        cmd <= C_PRE; cnt_clr <= 1'b1; init_step <= 4'd1;
                    end else if (init_step == 4'd1 && ge_rp) begin
                        cmd <= C_REF; cnt_clr <= 1'b1; init_step <= 4'd2;
                    end else if (init_step == 4'd2 && ge_rfc) begin
                        cmd <= C_REF; cnt_clr <= 1'b1; init_step <= 4'd3;
                    end else if (init_step == 4'd3 && ge_rfc) begin
                        // burst 4, sequential, CAS latency CL, burst writes
                        cmd <= C_MRS;
                        cnt_clr <= 1'b1; init_step <= 4'd4;
                    end else if (init_step == 4'd4 && ge_mrd) begin
                        state <= S_IDLE;
                    end
                end

                S_IDLE: begin
                    if (req) begin
                        pend   <= 1'b0;
                        we_run <= req_we;
                        first  <= req_a;
                        run_n  <= req_n;
                        ptr    <= {req_a[20:2], 2'b00};
                        cmd    <= C_ACT;
                        open <= 1'b1;
                        cnt_clr <= 1'b1; state <= S_WAIT;
                    end else if (idle_ref) begin
                        // nothing to do: pay a refresh now
                        cmd <= C_REF; ref_left <= 4'd0;
                        cnt_clr <= 1'b1; state <= S_REF;
                    end
                end

                S_WAIT: begin
                    last <= first + {2'd0, run_n} - 21'd1;    // (the same value again on a resume)
                    if (ge_rcd1) begin                         // the READ/WRITE goes out at ACT + T_RCD
                        bmask <= bmask_pre;
                        slot <= 2'd0; state <= S_RUN;
                    end
                end

                // one READ or WRITE every 4 cycles; the next row is opened in slot 1
                S_RUN: begin
                    slot <= slot + 2'd1;
                    if (slot == 2'd0) begin
                        cmd        <= we_run ? C_WRITE : C_READ;
                        // A10: auto-precharge when the run leaves this row, or ends here
                        more       <= !last_burst && owed != 4'd8;
                        open       <= !(row_end || last_burst || owed == 4'd8);
                        bmask <= bmask_nx; wmask <= bmask;
                        if (we_run) begin
                            // beat 0 now, with the command
                            wactive <= 1'b1; wbeat <= 2'd1; wword <= ptr + 21'd1;
                            dq_oe <= 1'b1;
                        end else begin
                            rp_v[PIPE-1 -: 4] <= bmask;           // beat k at PIPE-4+k
                        end
                        ptr <= nxt;
                    end
                    if (slot == 2'd1 && more && !open) begin
                        cmd <= C_ACT;                         // the next row, in the next bank
                        open <= 1'b1;
                    end
                    if (slot == 2'd3 && !more) begin
                        cnt_clr <= 1'b1; state <= S_DRAIN;
                    end
                end

                // the last burst's data, then its auto-precharge (T_WR + T_RP after
                // the last write beat; T_RP after a read's)
                S_DRAIN: begin
                    if (!wactive) dq_oe <= 1'b0;
                    if (drain_done) begin
                        cnt_clr <= 1'b1;
                        if (owed == 4'd8) begin
                            // a run paused for 8 refreshes: do them, then go on
                            resume <= (ptr[20:2] <= last[20:2]);
                            cmd <= C_REF; ref_left <= 4'd7;
                            state <= S_REF;
                        end else state <= S_IDLE;
                    end
                end

                S_REF: if (ref_done) begin
                    cnt_clr <= 1'b1;
                    if (ref_left != 4'd0) begin
                        cmd <= C_REF; ref_left <= ref_left - 4'd1; cnt_clr <= 1'b1;
                    end else if (resume) begin
                        resume <= 1'b0;
                        cmd <= C_ACT;
                        open <= 1'b1; state <= S_WAIT;
                    end else state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
            // a request is held until S_IDLE takes it (after the case, so that a request that
            // comes as another is taken is kept)
            if (go_now) begin
                pend <= 1'b1; pend_we <= wr_go; pend_a <= wr_go ? wr_addr : rd_addr; pend_n <= wr_go ? wr_len : rd_len;
            end
        end
    end
endmodule
