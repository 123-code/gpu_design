`default_nettype none
`timescale 1ns/1ns

// The weight-streaming engine (stream_engine.sv) on the real SDRAM controller
// and the protocol-checking SDRAM model, without the cores around it.
//
//   1. random commands: int4 / int8 weights, u8 / s8 activations, 1-4 users,
//      interleaved and per-user-contiguous inputs, any size and alignment,
//      one core or both at once, with data-memory grants refused at random
//      and other clients using the SDRAM meanwhile;
//   2. a chain of three layers from one SMV, each reading the last one's
//      outputs;
//   3. one big layer on a quiet SDRAM: how close to the bus's peak it runs.
//
// Results are recomputed here from the raw matrices. After every command the
// WHOLE of each data memory is compared, so a stray write fails too. The
// other clients are five, behind the arbiter top.sv uses. Their reads are
// checked against shadow copies, and none may wait longer than 200 cycles
// even when all five ask back to back: that is how often a board-link packet
// can arrive, and the link has room for only one.
//
//   +N=<random rounds> +SEED=<s>
module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg reset = 1;
    integer fails = 0;

    // ---------------- SDRAM ----------------
    localparam NC = 5;
    reg  [NC-1:0]    c_req = 0, c_we = 0;
    reg  [NC*21-1:0] c_addr;
    reg  [NC*32-1:0] c_wdata;
    reg  [NC*4-1:0]  c_wbe;
    wire [NC-1:0]    c_ack, c_rvalid, c_done;
    wire        req, we, ack, rvalid, done, init_done, s_req, s_take, s_valid;
    wire [20:0] addr, s_addr;
    wire [31:0] wdata, rdata;
    wire [3:0]  wbe;
    mem_arb #(.N(NC)) arb (
        .clk(clk), .reset(reset),
        .c_req(c_req), .c_we(c_we), .c_addr_p(c_addr), .c_wdata_p(c_wdata), .c_wbe_p(c_wbe),
        .c_ack(c_ack), .c_rvalid(c_rvalid), .c_done(c_done),
        .m_req(req), .m_we(we), .m_addr(addr), .m_wdata(wdata), .m_wbe(wbe),
        .m_ack(ack), .m_rvalid(rvalid), .m_done(done)
    );
    wire        cke, cs_n, ras_n, cas_n, we_n;
    wire [1:0]  ba;
    wire [10:0] a;
    wire [3:0]  dqm;
    wire [31:0] dq;
    sdram_ctrl #(.INIT_CYCLES(100), .REF_INTERVAL(750)) ctrl (
        .clk(clk), .reset(reset),
        .req(req), .we(we), .addr(addr), .wdata(wdata), .wbe(wbe),
        .ack(ack), .rvalid(rvalid), .rdata(rdata), .done(done), .init_done(init_done),
        .s_req(s_req), .s_addr(s_addr), .s_take(s_take), .s_valid(s_valid),
        .sdram_cke(cke), .sdram_cs_n(cs_n), .sdram_ras_n(ras_n), .sdram_cas_n(cas_n),
        .sdram_we_n(we_n), .sdram_ba(ba), .sdram_addr(a), .sdram_dqm(dqm), .sdram_dq(dq)
    );
    // Timing of a 64 Mbit part at 54 MHz (18.5 ns), refresh within 15.6 us
    sdram_model #(.ADDR_BITS(16), .T_RCD(2), .T_RP(2), .T_RC(4), .T_RAS(3), .T_RRD(1),
                  .T_REFI_MAX(842)) chip (
        .clk(~clk), .cke(cke), .cs_n(cs_n), .ras_n(ras_n), .cas_n(cas_n), .we_n(we_n),
        .ba(ba), .addr(a), .dqm(dqm), .dq(dq)
    );

    // ---------------- engine + the two cores' data memories ----------------
    reg  [1:0]  start = 0;
    reg  [12:0] desc [0:1];
    wire [1:0]  busy, rd_req, wr_hold, ewe;
    wire [12:0] rd_addr, ewaddr;
    wire [7:0]  ewdata, rdat0, rdat1;
    reg  [1:0]  deny = 0;
    reg         slow = 0;                       // refuse half of the read grants
    wire [1:0]  rd_gnt = rd_req & ~deny;
    reg  [12:0] junk = 0;
    always @(posedge clk) begin deny <= slow ? $random : 2'b00; junk <= $random; end
    stream_engine dut (
        .clk(clk), .reset(reset), .start(start), .desc_p({desc[1], desc[0]}), .busy(busy),
        .rd_req(rd_req), .rd_addr(rd_addr), .rd_gnt(rd_gnt), .rd_data_p({rdat1, rdat0}),
        .wr_hold(wr_hold), .we(ewe), .waddr(ewaddr), .wdata(ewdata),
        .s_req(s_req), .s_addr(s_addr), .s_take(s_take), .s_valid(s_valid), .s_data(rdata)
    );
    // Without a grant the port belongs to someone else: it reads elsewhere
    main_memory m0 (.clk(clk), .we(ewe[0]), .waddr(ewaddr), .wdata(ewdata),
                    .raddr(rd_gnt[0] ? rd_addr : junk), .rdata(rdat0));
    main_memory m1 (.clk(clk), .we(ewe[1]), .waddr(ewaddr), .wdata(ewdata),
                    .raddr(rd_gnt[1] ? rd_addr : junk), .rdata(rdat1));
    // The write port must have been held for a full cycle before each store
    // (the LSU write arbiter's last registered write is still landing then)
    reg [1:0] hold_d = 0;
    always @(posedge clk) begin
        hold_d <= wr_hold;
        if (ewe & ~(wr_hold & hold_d)) begin fails = fails + 1; $display("  store without holding the port"); end
    end

    // ---------------- other SDRAM clients ----------------
    // Clients 0..n_active-1 read and write at random, each in its own 1K words
    // from 0xE000 up: back to back if `rush`, else with pauses.
    integer n_active = 0, max_wait = 0, n_ops = 0;
    reg     rush = 0;
    genvar  g;
    generate for (g = 0; g < NC; g = g + 1) begin : client
        reg [31:0] shadow [0:1023];
        reg [7:0]  line;
        reg [1:0]  beat;
        integer    k, waited;
        initial begin
            for (k = 0; k < 1024; k = k + 1) shadow[k] = 0;
            wait (init_done);
            forever begin
                @(posedge clk);
                if (g < n_active) begin
                    if (!rush) repeat ($urandom % 200) @(posedge clk);
                    line = $random; beat = 0; waited = 0;
                    c_we[g] <= $random; c_wdata[g*32 +: 32] <= $random; c_wbe[g*4 +: 4] <= $random;
                    c_addr[g*21 +: 21] <= 21'h0e000 + g*1024 + {line, 2'b00};
                    c_req[g] <= 1;
                    @(posedge clk);
                    while (!c_ack[g]) begin waited = waited + 1; @(posedge clk); end
                    c_req[g] <= 0; n_ops = n_ops + 1;
                    if (waited > max_wait) max_wait = waited;
                    if (c_we[g]) for (k = 0; k < 4; k = k + 1)
                        if (c_wbe[g*4 + k]) shadow[{line, 2'b00}][k*8 +: 8] = c_wdata[g*32 + k*8 +: 8];
                    while (!c_done[g]) begin
                        if (c_rvalid[g]) begin
                            if (rdata !== shadow[{line, beat}]) begin
                                fails = fails + 1;
                                $display("  client %0d read %h, want %h", g, rdata, shadow[{line, beat}]);
                            end
                            beat = beat + 1;
                        end
                        @(posedge clk);
                    end
                end
            end
        end
    end endgenerate

    // ---------------- jobs ----------------
    // Job j's matrix; element (o, i) at o*2048 + i of its half
    reg signed [7:0] W [0:(1<<21)-1];
    integer ni [0:1], no [0:1], nu [0:1], sh [0:1], xb [0:1], yb [0:1], st [0:1], db [0:1], wb [0:1];
    reg     i8 [0:1], xs [0:1], ys [0:1];
    reg [7:0] want [0:16383];                   // expected data memories, both cores

    function automatic [7:0] peek(input integer j, input integer ad);
        peek = j ? m1.mem[ad] : m0.mem[ad];
    endfunction
    task poke(input integer j, input integer ad, input [7:0] v);
        begin if (j) m1.mem[ad] = v; else m0.mem[ad] = v; want[j*8192 + ad] = v; end
    endtask
    function automatic integer rnd(input integer lo, input integer hi);
        rnd = lo + ($urandom % (hi - lo + 1));
    endfunction
    // address of value i of user u in job j's inputs / outputs
    function automatic integer xaddr(input integer j, input integer u, input integer i);
        xaddr = st[j] == 0 ? xb[j] + (i>>2)*4*nu[j] + 4*u + (i&3) : xb[j] + u*st[j] + i;
    endfunction
    function automatic integer yaddr(input integer j, input integer u, input integer o_);
        yaddr = yb[j] + (o_>>2)*4*nu[j] + 4*u + (o_&3);
    endfunction

    // Write job j's 16-byte descriptor at address `ad`
    task put_desc(input integer j, input integer ad, input chain);
        begin
            poke(j, ad+0, wb[j]);  poke(j, ad+1, wb[j] >> 8);  poke(j, ad+2, wb[j] >> 16);
            poke(j, ad+3, {chain, 2'b00, ys[j], xs[j], i8[j], 2'b00} | (nu[j] - 1));
            poke(j, ad+4, ni[j]);  poke(j, ad+5, ni[j] >> 8);
            poke(j, ad+6, no[j]);  poke(j, ad+7, no[j] >> 8);
            poke(j, ad+8, xb[j]);  poke(j, ad+9, xb[j] >> 8);
            poke(j, ad+10, yb[j]); poke(j, ad+11, yb[j] >> 8);
            poke(j, ad+12, st[j]); poke(j, ad+13, st[j] >> 8);
            poke(j, ad+14, sh[j]); poke(j, ad+15, 0);
        end
    endtask

    // Random weights for job j, packed into the SDRAM. Slots past n_in hold
    // junk: the engine must not let them count. Full-range values are more
    // likely than chance, to reach the clamp and the widest sums.
    task put_weights(input integer j);
        integer t, o_, i, per, lo, hi, wd, n; reg [7:0] v;
        begin
            per = i8[j] ? 16 : 32;
            lo = i8[j] ? -128 : -8; hi = i8[j] ? 127 : 7;
            for (t = 0; t*per < ni[j]; t = t + 1)
                for (o_ = 0; o_ < no[j]; o_ = o_ + 1)
                    for (i = 0; i < per; i = i + 1) begin
                        n = $urandom % 8;
                        v = n == 0 ? lo : n == 1 ? hi : rnd(lo, hi);
                        if (t*per + i < ni[j]) W[j*(1<<20) + o_*2048 + t*per + i] = v;
                        wd = (wb[j] >> 2) + (t*no[j] + o_)*4 + (i8[j] ? i >> 2 : i >> 3);
                        if (i8[j]) chip.mem[wd][(i & 3)*8 +: 8] = v;
                        else       chip.mem[wd][(i & 7)*4 +: 4] = v[3:0];
                    end
        end
    endtask

    // What job j must leave in its data memory, from the inputs there now
    task compute(input integer j);
        integer u, o_, i, acc, x;
        begin
            for (u = 0; u < nu[j]; u = u + 1)
                for (o_ = 0; o_ < no[j]; o_ = o_ + 1) begin
                    acc = 0;
                    for (i = 0; i < ni[j]; i = i + 1) begin
                        x = want[j*8192 + xaddr(j, u, i)];
                        if (xs[j] && x > 127) x = x - 256;
                        acc = acc + W[j*(1<<20) + o_*2048 + i] * x;
                    end
                    acc = acc >>> sh[j];
                    if (ys[j]) acc = acc > 127 ? 127 : acc < -128 ? -128 : acc;
                    else       acc = acc > 255 ? 255 : acc < 0 ? 0 : acc;
                    want[j*8192 + yaddr(j, u, o_)] = acc;
                end
        end
    endtask

    task check(input integer j);
        integer ad, bad;
        begin
            bad = 0;
            for (ad = 0; ad < 8192; ad = ad + 1)
                if (peek(j, ad) !== want[j*8192 + ad]) begin
                    bad = bad + 1;
                    if (bad <= 3) $display("  core %0d byte %0d: got %h want %h", j, ad, peek(j, ad), want[j*8192 + ad]);
                end
            if (bad != 0) begin
                fails = fails + 1;
                $display("  MISMATCH core %0d: %0d bytes; %0d users %0d->%0d int%0d x%s y%s stride=%0d shift=%0d",
                         j, bad, nu[j], ni[j], no[j], i8[j] ? 8 : 4, xs[j] ? "s8" : "u8", ys[j] ? "s8" : "u8", st[j], sh[j]);
            end
        end
    endtask

    // Lay job j out: descriptor, inputs, outputs, with gaps, anywhere
    task place(input integer j, input planar);
        integer ad;
        begin
            db[j] = rnd(0, 40);
            xb[j] = db[j] + 16 + rnd(0, 9);
            st[j] = planar ? ni[j] + rnd(0, 5) : 0;
            ad = xb[j] + (planar ? nu[j]*st[j] : ((ni[j]+3)>>2)*4*nu[j]);
            yb[j] = ad + rnd(0, 9);
        end
    endtask
    function automatic integer extent(input integer j);
        extent = yb[j] + ((no[j]+3)>>2)*4*nu[j];
    endfunction

    integer took;
    task go(input [1:0] which);
        begin
            desc[0] = db[0]; desc[1] = db[1]; took = 0;
            @(posedge clk); start <= which;
            @(posedge clk); start <= 0;
            @(posedge clk);
            while (busy != 0 && took < 100000) begin took = took + 1; @(posedge clk); end
            if (busy != 0) begin
                $display("RESULT: FAIL - the engine never finished");
                $finish;
            end
        end
    endtask

    // Bandwidth: words delivered between a command's first and last word
    integer words = 0, t_first = 0, t_last = 0, cyc = 0;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (s_valid) begin if (words == 0) t_first <= cyc; t_last <= cyc; words <= words + 1; end
    end

    integer n_rounds, seed, r, j, ad, t0, macs, l, s_x, s_y;
    reg [1:0] which;
    initial begin
        if (!$value$plusargs("N=%d", n_rounds)) n_rounds = 60;
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        r = $urandom(seed); r = $random(seed);
        repeat (5) @(posedge clk);
        reset <= 0;
        wait (init_done);

        // ---- 1. random commands ----
        for (r = 0; r < n_rounds; r = r + 1) begin
            which = (r % 3 == 0) ? 2'b11 : (r % 3 == 1) ? 2'b01 : 2'b10;
            slow = $random; n_active = r % 2 == 0 ? 0 : 1 + (r / 2) % NC; rush = $random;
            if (r == 3) begin n_active = NC; rush = 1; end
            for (j = 0; j < 2; j = j + 1) begin
                for (ad = 0; ad < 8192; ad = ad + 1) poke(j, ad, $random);
                if (which[j]) begin
                    ys[j] = $random; xs[j] = $random; i8[j] = $random;
                    // small, wide and tall shapes; sizes around the tile edges
                    nu[j] = rnd(1, 4);
                    case ($urandom % 4)
                        0: begin ni[j] = rnd(1, 40);   no[j] = rnd(1, 9);   end
                        1: begin ni[j] = rnd(1, 700);  no[j] = rnd(1, 12);  end
                        2: begin ni[j] = rnd(1, 70);   no[j] = rnd(1, 512); end
                        3: begin ni[j] = 16*rnd(1, 9); no[j] = 4*rnd(1, 20); end
                    endcase
                    if (r == 0) begin ni[j] = 1; no[j] = 1; end
                    if (r == 1) begin ni[j] = 2048; no[j] = 1; nu[j] = 3; i8[j] = 1; end
                    if (r == 2) begin ni[j] = 2048; no[j] = 1; nu[j] = 3; i8[j] = 0; end
                    if (r == 3) begin ni[j] = 65; no[j] = 512; end
                    sh[j] = $urandom % (i8[j] ? 16 : 12);
                    wb[j] = j*32'h1c000 + 16*rnd(0, 300);
                    place(j, $random);
                    if (extent(j) > 8192) $display("RESULT: FAIL - testbench: job too big");
                    put_weights(j);
                    put_desc(j, db[j], 1'b0);
                    compute(j);
                end
            end
            go(which);
            check(0); check(1);
        end
        n_active = 0; slow = 0;
        repeat (300) @(posedge clk);
        $display("random: %0d rounds, %0d operations by other clients, longest wait %0d cycles",
                 n_rounds, n_ops, max_wait);
        if (n_ops < n_rounds) begin fails = fails + 1; $display("  too little competing traffic"); end
        if (max_wait > 200) begin fails = fails + 1; $display("  a client waited too long"); end

        // ---- 2. three chained layers, one SMV ----
        for (r = 0; r < 4; r = r + 1) begin
            for (ad = 0; ad < 8192; ad = ad + 1) poke(0, ad, $random);
            nu[0] = 4 - r; ni[0] = 70 - r; no[0] = 45; db[0] = 8; xb[0] = 100; yb[0] = 500; wb[0] = 32;
            for (l = 0; l < 3; l = l + 1) begin
                i8[0] = l != 1; xs[0] = l == 2; ys[0] = l == 1; st[0] = l == 0 ? 80 : 0;
                sh[0] = l == 1 ? 6 : 11;
                put_weights(0);
                // the descriptor of the last layer does not chain
                put_desc(0, 8 + 16*l, l != 2);
                compute(0);
                wb[0] = wb[0] + 16*no[0]*((ni[0] + 15) >> (i8[0] ? 4 : 5)) + 16*no[0];
                xb[0] = yb[0]; yb[0] = yb[0] + 300; ni[0] = no[0]; no[0] = l == 0 ? 33 : 10;
            end
            go(2'b01);
            check(0); check(1);
        end

        // ---- 3. bandwidth: 512 -> 256, int4, 4 users ----
        for (ad = 0; ad < 8192; ad = ad + 1) poke(0, ad, $random);
        nu[0] = 4; ni[0] = 512; no[0] = 256; i8[0] = 0; xs[0] = 0; ys[0] = 0; sh[0] = 8; wb[0] = 0;
        db[0] = 0; xb[0] = 64; yb[0] = 4096; st[0] = 0;
        put_weights(0); put_desc(0, 0, 1'b0); compute(0);
        repeat (3) @(posedge clk);
        words = 0; t0 = cyc;
        go(2'b01);
        t0 = cyc - t0; macs = 4 * 512 * 256;
        check(0);
        $display("512x256 int4, 4 users: %0d cycles, %0d.%0d MACs/cycle, %0d%% of the bus's peak while streaming, %0d.%02d memory bits/MAC",
                 t0, macs/t0, (macs*10/t0) % 10, words*100/(t_last - t_first + 1),
                 words*32/macs, (words*3200/macs) % 100);
        if (words != 512*256/8) begin fails = fails + 1; $display("  read %0d words, want %0d", words, 512*256/8); end
        if (words*100/(t_last - t_first + 1) < 97) begin fails = fails + 1; $display("  stream too slow"); end

        $display("SDRAM: %0d activates, %0d reads, %0d writes, %0d refreshes, %0d violations",
                 chip.activates, chip.reads, chip.writes, chip.refreshes, chip.violations);
        if (chip.violations != 0) fails = fails + 1;
        if (fails == 0) $display("RESULT: PASS - weight streaming: every output exact, protocol clean, bus over 97%% busy");
        else            $display("RESULT: FAIL - %0d problem(s)", fails);
        $finish;
    end
    initial begin
        repeat (4000000) @(posedge clk);
        $display("RESULT: FAIL - timeout");
        $finish;
    end
endmodule
