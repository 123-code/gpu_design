`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// Tang Nano 20K top for the decode engine: stories15M for 8 users, alone.
//
// 27 MHz crystal -> rPLL -> CLK_HZ: 108 MHz by default (27 x 4 / 1; VCO 864 MHz), where the SDRAM's
// bandwidth is the engine's only limit. Every path of oss_build/build_llm.sh's routed design closes at
// 112.4 MHz at the slow corner (oss_build/sta.py; with nextpnr seeds 5 and 13, 121.5 and 112.2). Every
// multiplier has its own input and output registers on, so no path goes through a multiply: the
// result is the same with the multiply taken as 6 ns as at 4, and what is assumed is the registers'
// setup and clock-to-output (0.5 ns) and that the multiply fits between them, which neither tool
// checks. The engine and its SDRAM controller run on it; the SDRAM gets the inverted clock, as in
// src/top.sv. The SDRAM's pins are not timed by any tool here. A read word is sampled a cycle later
// than an ideal bus would allow (CAP 1, a cycle more a run): with half a cycle, 4.6 ns, an access
// time of 5 ns or more rules CAP 0 out. With a CAS-latency-3 SDRAM's typical 5.4 ns access and 2.7 ns
// hold (this chip's are not at hand), CAP 1 reads every word right in simulation for a round trip
// through the pins of 2.0 to 8.0 ns (make sim-llm-sdram runs 4).
//
// UART (115200 8N1 unless BAUD says otherwise), the PC talks first:
//   'W' a0 a1 a2 then 256 bytes   write 64 words at word address a (each
//                                  word little-endian); replies 'K' when written
//   'S' n                          run n positions for the 8 users of the image
// The chip sends, for every user's every word: 'T' user row_lo row_hi, and
// 'D' when the n positions are done. software/llm_engine.py builds the image.
// LEDs (active low): 0 SDRAM ready, 1 running, 2 a word went out.
// ============================================================================
module llm_top #(
    parameter CLK_HZ = 108000000,
    parameter BAUD   = 115200,
    parameter FBDIV  = 3,                // 27 MHz x (FBDIV + 1) / (IDIV + 1)
    parameter IDIV   = 0,
    parameter ODIV   = 8,                // VCO = CLKOUT x ODIV (500..1250 MHz)
    parameter CAP    = 1,                // the SDRAM's read word sampled a cycle later than an ideal bus would
    parameter SDRAM_INIT = CLK_HZ / 5000,    // 200 us
    parameter T_REFI = CLK_HZ / 72000        // a refresh every 13.9 us (the SDRAM wants < 15.6)
) (
    input  wire        clk,
    input  wire        uart_rx_in,
    output wire        uart_tx_out,
    output wire [5:0]  led,
    output wire        O_sdram_clk,
    output wire        O_sdram_cke,
    output wire        O_sdram_cs_n,
    output wire        O_sdram_cas_n,
    output wire        O_sdram_ras_n,
    output wire        O_sdram_wen_n,
    output wire [3:0]  O_sdram_dqm,
    output wire [10:0] O_sdram_addr,
    output wire [1:0]  O_sdram_ba,
    inout  wire [31:0] IO_sdram_dq
);
    // ---- clock and reset ----
    wire sys_clk, lock;
`ifdef SYNTH
    rPLL #(
        .FCLKIN("27"), .IDIV_SEL(IDIV), .FBDIV_SEL(FBDIV), .ODIV_SEL(ODIV),
        .DYN_IDIV_SEL("false"), .DYN_FBDIV_SEL("false"), .DYN_ODIV_SEL("false"),
        .PSDA_SEL("0000"), .DYN_DA_EN("false"), .DUTYDA_SEL("1000"),
        .CLKOUT_FT_DIR(1'b1), .CLKOUTP_FT_DIR(1'b1), .CLKOUT_DLY_STEP(0), .CLKOUTP_DLY_STEP(0),
        .CLKFB_SEL("internal"), .CLKOUT_BYPASS("false"), .CLKOUTP_BYPASS("false"), .CLKOUTD_BYPASS("false"),
        .DYN_SDIV_SEL(2), .CLKOUTD_SRC("CLKOUT"), .CLKOUTD3_SRC("CLKOUT"), .DEVICE("GW2A-18C")
    ) u_pll (
        .CLKOUT(sys_clk), .LOCK(lock), .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(),
        .RESET(1'b0), .RESET_P(1'b0), .CLKIN(clk), .CLKFB(1'b0),
        .FBDSEL(6'b0), .IDSEL(6'b0), .ODSEL(6'b0), .PSDA(4'b0), .DUTYDA(4'b0), .FDLY(4'b0));
`else
    assign sys_clk = clk;
    assign lock = 1'b1;
`endif
    reg [3:0] por = 4'd0;
    always @(posedge sys_clk) if (!(&por)) por <= por + 4'd1;
    reg reset = 1'b1;
    always @(posedge sys_clk) reset <= !(&por) || !lock;

    // ---- the SDRAM, shared by the loader and the engine ----
    wire        sd_busy, sd_init, rd_valid, wr_next;
    wire [31:0] rd_data;
    wire        e_rd_go, e_wr_go;
    wire [20:0] e_rd_addr, e_wr_addr;
    wire [18:0] e_rd_len, e_wr_len;
    wire [31:0] e_wr_data;
    wire [3:0]  e_wr_be;
    reg         l_wr_go;
    reg  [20:0] l_wr_addr;
    wire        running;
    llm_sdram #(.CAP(CAP), .INIT_CYCLES(SDRAM_INIT), .T_REFI(T_REFI)) u_sdram (
        .clk(sys_clk), .reset(reset), .init_done(sd_init), .busy(sd_busy),
        .rd_go(e_rd_go), .rd_addr(e_rd_addr), .rd_len(e_rd_len), .rd_valid(rd_valid), .rd_data(rd_data),
        .wr_go(running ? e_wr_go : l_wr_go), .wr_addr(running ? e_wr_addr : l_wr_addr),
        .wr_len(running ? e_wr_len : 19'd64), .wr_next(wr_next),
        .wr_data(running ? e_wr_data : l_word), .wr_be(running ? e_wr_be : 4'b1111),
        .sdram_cke(O_sdram_cke), .sdram_cs_n(O_sdram_cs_n), .sdram_ras_n(O_sdram_ras_n),
        .sdram_cas_n(O_sdram_cas_n), .sdram_we_n(O_sdram_wen_n), .sdram_ba(O_sdram_ba),
        .sdram_addr(O_sdram_addr), .sdram_dqm(O_sdram_dqm), .sdram_dq(IO_sdram_dq));
    assign O_sdram_clk = ~sys_clk;

    // ---- the engine ----
    reg         e_start;
    reg  [7:0]  e_steps;
    wire        tok_valid, ckpt;
    wire [2:0]  tok_user;
    wire [12:0] tok_row;
    wire [7:0]  tok_pos, ckpt_id, ckpt_pos;
    llm_engine u_engine (
        .clk(sys_clk), .reset(reset), .start(e_start), .nsteps(e_steps), .running(running),
        .sd_busy(sd_busy), .rd_go(e_rd_go), .rd_addr(e_rd_addr), .rd_len(e_rd_len), .rd_valid(rd_valid), .rd_data(rd_data),
        .wr_go(e_wr_go), .wr_addr(e_wr_addr), .wr_len(e_wr_len), .wr_next(wr_next), .wr_data(e_wr_data), .wr_be(e_wr_be),
        .tok_valid(tok_valid), .tok_user(tok_user), .tok_row(tok_row), .tok_pos(tok_pos),
        .ckpt(ckpt), .ckpt_id(ckpt_id), .ckpt_pos(ckpt_pos));

    // ---- UART ----
    wire [7:0] rx_byte;
    wire       rx_valid;
    uart_rx #(.CLK_FREQ(CLK_HZ), .BAUD_RATE(BAUD)) u_rx (
        .clk(sys_clk), .reset(reset), .rx_in(uart_rx_in), .rx_byte(rx_byte), .rx_valid(rx_valid));
    reg  [7:0] tx_byte;
    reg        tx_start;
    wire       tx_busy;
    uart_tx #(.BAUD_LIMIT(CLK_HZ / BAUD)) u_tx (
        .clk(sys_clk), .reset(reset), .data_in(tx_byte), .tx_start(tx_start), .tx_out(uart_tx_out), .tx_busy(tx_busy));

    // bytes to send: a FIFO (a position gives 8 words, 32 bytes, in about 1.2M cycles;
    // the UART sends one in 9,375)
    reg [7:0] txq [0:63];
    reg [5:0] txq_w, txq_r;
    reg [7:0] push_b [0:3];
    reg [2:0] push_n;                    // bytes still to push from push_b
    reg [1:0] push_i;
    always @(posedge sys_clk) begin
        tx_start <= 1'b0;
        begin
            if (push_n != 0) begin
                txq[txq_w] <= push_b[push_i]; txq_w <= txq_w + 6'd1; push_i <= push_i + 2'd1; push_n <= push_n - 3'd1;
            end else if (tok_valid) begin
                push_b[0] <= "T"; push_b[1] <= {5'd0, tok_user}; push_b[2] <= tok_row[7:0]; push_b[3] <= {3'd0, tok_row[12:8]};
                push_n <= 3'd4; push_i <= 0;
            end else if (reply_k) begin
                push_b[0] <= "K"; push_n <= 3'd1; push_i <= 0;
            end else if (reply_d) begin
                push_b[0] <= "D"; push_n <= 3'd1; push_i <= 0;
            end
            if (!tx_busy && !tx_start && txq_r != txq_w && !tx_wait) begin
                tx_byte <= txq[txq_r]; txq_r <= txq_r + 6'd1; tx_start <= 1'b1;
            end
        end
        if (reset) begin txq_w <= 0; txq_r <= 0; push_n <= 0; push_i <= 0; end      // (last: only what it names is reset)
    end
    // uart_tx takes a cycle to raise tx_busy
    reg tx_wait;
    always @(posedge sys_clk) tx_wait <= tx_start;

    // ---- commands ----
    localparam C_IDLE = 3'd0, C_ADDR = 3'd1, C_DATA = 3'd2, C_WRITE = 3'd3, C_STEPS = 3'd4, C_RUN = 3'd5;
    reg [2:0]  c_state;
    reg [1:0]  c_k;
    reg [7:0]  c_n;
    reg [31:0] lbuf [0:63];
    reg [31:0] l_word;
    reg [5:0]  l_wi;                     // word being gathered
    reg [1:0]  l_bi;                     // byte within it
    reg [31:0] l_acc;
    reg [5:0]  l_ri, l_ri1;              // word being written, and the one after
    reg        reply_k, reply_d, was_running, wrote;
    reg        sd_busy_t;                // the controller's busy, a cycle late (it holds a request made on a stale one)
    always @(posedge sys_clk) sd_busy_t <= sd_busy || reset;
    always @(posedge sys_clk) l_word <= lbuf[wr_next && !running ? l_ri1 : l_ri];
    always @(posedge sys_clk) begin
        l_wr_go <= 1'b0; e_start <= 1'b0; reply_k <= 1'b0; reply_d <= 1'b0;
        was_running <= running;
        if (was_running && !running) reply_d <= 1'b1;
        case (c_state)
            C_IDLE: if (rx_valid) begin
                if (rx_byte == "W") begin c_state <= C_ADDR; c_k <= 0; end
                if (rx_byte == "S") c_state <= C_STEPS;
            end
            C_ADDR: if (rx_valid) begin
                case (c_k)
                    2'd0: l_wr_addr[7:0] <= rx_byte;
                    2'd1: l_wr_addr[15:8] <= rx_byte;
                    default: l_wr_addr[20:16] <= rx_byte[4:0];
                endcase
                if (c_k == 2'd2) begin c_state <= C_DATA; l_wi <= 0; l_bi <= 0; l_ri <= 0; l_ri1 <= 6'd1; end
                c_k <= c_k + 2'd1;
            end
            C_DATA: if (rx_valid) begin
                l_acc <= {rx_byte, l_acc[31:8]};
                l_bi <= l_bi + 2'd1;
                if (l_bi == 2'd3) begin
                    lbuf[l_wi] <= {rx_byte, l_acc[31:8]};
                    l_wi <= l_wi + 6'd1;
                    if (l_wi == 6'd63) begin c_state <= C_WRITE; wrote <= 1'b0; end   // (l_ri, l_ri1: 0, 1 since C_ADDR)
                end
            end
            C_WRITE: begin
                if (wr_next) begin l_ri <= l_ri1; l_ri1 <= l_ri1 + 6'd1; end
                if (!wrote && !sd_busy_t && sd_init) begin l_wr_go <= 1'b1; wrote <= 1'b1; end
                else if (wrote && !l_wr_go && !sd_busy_t) begin reply_k <= 1'b1; c_state <= C_IDLE; end
            end
            C_STEPS: if (rx_valid) begin e_steps <= rx_byte; c_state <= C_RUN; end
            C_RUN: if (sd_init && !running) begin e_start <= 1'b1; c_state <= C_IDLE; end
            default: c_state <= C_IDLE;
        endcase
        if (reset) begin c_state <= C_IDLE; wrote <= 1'b0; end      // (last: only what it names is reset)
    end

    reg [23:0] blink;
    always @(posedge sys_clk) if (tok_valid) blink <= 24'hffffff; else if (blink != 0) blink <= blink - 24'd1;
    assign led = ~{3'b000, blink != 0, running, sd_init};
endmodule
