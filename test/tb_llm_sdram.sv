`default_nettype none
`timescale 1ns/10ps

// llm_sdram.sv against test/sdram_model.sv at 108 MHz timing (CAS latency 3):
// random reads and writes of random lengths, starts and byte masks, every
// word checked against a copy, the protocol checked by the model, refresh
// kept up on average, and how close a long read comes to a word a cycle.
// By default an ideal bus and CAP 0; make sim-llm-sdram also runs the board's case: CAP 1, a
// 9.26 ns clock, and a read word on the pins from D_AC after the SDRAM's clock edge to D_OH after
// the next (the SDRAM's access and hold times plus the pins' round trip, all assumed).
module tb #(
    parameter integer CAP = 0,
    parameter real HALF = 5.0,           // ns: half the clock
    parameter real D_AC = 1.0,           // ns: sdram_model's read timing
    parameter real D_OH = 1.0
);
    localparam T_REFI = 1500;
    reg clk = 0;
    always #(HALF) clk = ~clk;
    integer cyc_n = 0;                   // (cycles, not time: the clock is a parameter)
    always @(posedge clk) cyc_n = cyc_n + 1;
    reg reset = 1;

    reg         rd_go = 0, wr_go = 0;
    reg  [20:0] rd_addr = 0, wr_addr = 0;
    reg  [18:0] rd_len = 0, wr_len = 0;
    wire        rd_valid, wr_next, busy, init_done;
    wire [31:0] rd_data;
    reg  [31:0] wr_data;
    reg  [3:0]  wr_be;
    wire cke, cs_n, ras_n, cas_n, we_n;
    wire [1:0] ba; wire [10:0] addr; wire [3:0] dqm; wire [31:0] dq;

    llm_sdram #(.CL(3), .CAP(CAP), .T_RCD(3), .T_RP(3), .T_WR(2), .T_RFC(8), .T_REFI(T_REFI), .INIT_CYCLES(200)) dut (
        .clk(clk), .reset(reset), .init_done(init_done), .busy(busy),
        .rd_go(rd_go), .rd_addr(rd_addr), .rd_len(rd_len), .rd_valid(rd_valid), .rd_data(rd_data),
        .wr_go(wr_go), .wr_addr(wr_addr), .wr_len(wr_len), .wr_next(wr_next), .wr_data(wr_data), .wr_be(wr_be),
        .sdram_cke(cke), .sdram_cs_n(cs_n), .sdram_ras_n(ras_n), .sdram_cas_n(cas_n), .sdram_we_n(we_n),
        .sdram_ba(ba), .sdram_addr(addr), .sdram_dqm(dqm), .sdram_dq(dq));
    // a -6 part at 108 MHz: tRCD 18 ns, tRP 18, tRC 60, tRAS 42, tRRD 12 ns.
    // Refresh: 8 may be postponed, so the longest gap is 9 intervals.
    sdram_model #(.ADDR_BITS(21), .T_RCD(3), .T_RP(3), .T_RC(7), .T_RAS(5), .T_RRD(2), .T_REFI_MAX(9 * T_REFI + 100),
                  .D_AC(D_AC), .D_OH(D_OH)) chip (
        .clk(~clk), .cke(cke), .cs_n(cs_n), .ras_n(ras_n), .cas_n(cas_n), .we_n(we_n),
        .ba(ba), .addr(addr), .dqm(dqm), .dq(dq));

    // the copy, and the data each write offers: word k of the run
    reg [31:0] shadow [0:(1<<21)-1];
    reg [31:0] wvals [0:4095];
    reg [3:0]  wbes  [0:4095];
    integer wk;
    always @(*) begin wr_data = wvals[wk]; wr_be = wbes[wk]; end
    always @(posedge clk) if (wr_next) wk <= wk + 1;

    integer got, errors = 0, k, n, runs, cycles, words_long = 0, cycles_long = 0, t0;
    reg [20:0] a;
    reg [31:0] exp, seed;
    initial begin
        for (k = 0; k < (1 << 21); k = k + 1) shadow[k] = 32'd0;
        repeat (5) @(posedge clk);
        reset = 0;
        wait (init_done);
        @(posedge clk);
        seed = 1;
        for (runs = 0; runs < 400; runs = runs + 1) begin
            while (busy) @(posedge clk);
            seed = seed * 1103515245 + 12345;
            if (seed[30:29] == 2'd0) begin
                // a write: 1..64 words anywhere, random byte masks
                n = 1 + seed[25:20];
                a = $random;
                for (k = 0; k < n; k = k + 1) begin
                    wvals[k] = $random; wbes[k] = $random;
                    if (seed[16]) wbes[k] = 4'b1111;
                end
                wk = 0;
                // half the requests come a cycle late, as the engine's do (a refresh may start then)
                if (seed[15]) @(posedge clk);
                wr_addr <= a; wr_len <= n; wr_go <= 1;
                @(posedge clk); wr_go <= 0;
                for (k = 0; k < n; k = k + 1) begin
                    exp = shadow[(a + k) & 21'h1fffff];
                    if (wbes[k][0]) exp[7:0]   = wvals[k][7:0];
                    if (wbes[k][1]) exp[15:8]  = wvals[k][15:8];
                    if (wbes[k][2]) exp[23:16] = wvals[k][23:16];
                    if (wbes[k][3]) exp[31:24] = wvals[k][31:24];
                    shadow[(a + k) & 21'h1fffff] = exp;
                end
                while (busy) @(posedge clk);
                if (wk != n) begin
                    $display("write of %0d words at %0d: %0d taken", n, a, wk); errors = errors + 1;
                end
            end else begin
                // a read: usually short, sometimes 20,000 words (rows, banks, refresh)
                n = seed[28] ? 20000 : 1 + seed[27:18];
                a = (runs < 40) ? ($random & 21'h00ffff) : $random;
                if (n == 20000 && a > 21'h1fffff - 20000) a = a - 20000;
                if (seed[14]) @(posedge clk);
                rd_addr <= a; rd_len <= n; rd_go <= 1;
                @(posedge clk); rd_go <= 0;
                got = 0; t0 = cyc_n;
                while (busy || got < n) begin
                    @(posedge clk);
                    if (rd_valid) begin
                        if (got >= n) begin
                            $display("read of %0d at %0d: an extra word", n, a); errors = errors + 1;
                        end else if (rd_data !== shadow[(a + got) & 21'h1fffff]) begin
                            if (errors < 10) $display("read of %0d at %0d: word %0d is %h, wanted %h", n, a, got,
                                                       rd_data, shadow[(a + got) & 21'h1fffff]);
                            errors = errors + 1;
                        end
                        got = got + 1;
                    end
                    if (cyc_n - t0 > 1000 * 1000) begin
                        $display("read of %0d at %0d: stuck after %0d words", n, a, got); errors = errors + 1;
                        $finish;
                    end
                end
                if (n == 20000) begin
                    words_long = words_long + n; cycles_long = cycles_long + (cyc_n - t0);
                end
            end
        end
        // The race the engine meets: it sees busy low at an edge and raises its request after
        // it, and at that edge the controller starts an owed refresh. 8 reads and 8 writes
        // aimed at that edge: each must still run.
        for (runs = 0; runs < 16; runs = runs + 1) begin
            while (busy) @(posedge clk);
            while (dut.ref_cnt != T_REFI - 1) @(posedge clk);
            @(posedge clk);                          // a refresh is owed now
            @(posedge clk);                          // ... and starts at this edge, where busy was low
            n = 1 + runs; a = 21'h1000 * runs + 21'd3;
            if (runs % 2 == 0) begin
                wk = 0;
                for (k = 0; k < n; k = k + 1) begin wvals[k] = $random; wbes[k] = 4'b1111; shadow[a + k] = wvals[k]; end
                wr_addr <= a; wr_len <= n; wr_go <= 1;
                @(posedge clk); wr_go <= 0;
                t0 = cyc_n;
                while (busy) begin
                    @(posedge clk);
                    if (cyc_n - t0 > 10 * 1000) begin $display("raced write of %0d words: stuck", n); errors = errors + 1; $finish; end
                end
                if (wk != n) begin $display("raced write of %0d words: %0d taken", n, wk); errors = errors + 1; end
            end else begin
                rd_addr <= a - 21'h1000; rd_len <= n - 1; rd_go <= 1;      // the words just written
                @(posedge clk); rd_go <= 0;
                got = 0; t0 = cyc_n;
                while (busy || got < n - 1) begin
                    @(posedge clk);
                    if (rd_valid) begin
                        if (rd_data !== shadow[a - 21'h1000 + got]) begin
                            $display("raced read: word %0d is %h, wanted %h", got, rd_data, shadow[a - 21'h1000 + got]);
                            errors = errors + 1;
                        end
                        got = got + 1;
                    end
                    if (cyc_n - t0 > 10 * 1000) begin $display("raced read of %0d words: stuck", n - 1); errors = errors + 1; $finish; end
                end
            end
        end
        cycles = cyc_n;
        $display("%0d words in long reads at %.4f words a cycle; %0d refreshes in %0d cycles (%0d owed by the rule)",
                 words_long, 1.0 * words_long / cycles_long, chip.refreshes, cycles, cycles / T_REFI);
        if (chip.refreshes + 8 < cycles / T_REFI) begin
            $display("refresh fell behind"); errors = errors + 1;
        end
        if (errors == 0 && chip.violations == 0 && dut.check_errors == 0)
            $display("RESULT: PASS - llm_sdram, CAP %0d, %.2f ns clock, reads on the pins %.1f to %.1f ns: 400 random runs and 16 raced with a refresh exact, protocol clean, %.1f%% of a word a cycle on long reads",
                     CAP, 2.0 * HALF, D_AC, D_OH, 100.0 * words_long / cycles_long);
        else
            $display("RESULT: FAIL - llm_sdram, CAP %0d, %.2f ns clock, reads on the pins %.1f to %.1f ns: %0d wrong words, %0d protocol violations, %0d controller check errors",
                     CAP, 2.0 * HALF, D_AC, D_OH, errors, chip.violations, dut.check_errors);
        $finish;
    end
endmodule
