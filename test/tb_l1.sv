`default_nettype none
`timescale 1ns/1ns

// The per-core L1 (l1_cache.sv) on its own: random loads and stores, one of
// each in flight, over 6 pages x 3 sets x 8 halfwords. The pages collide in
// every set, so a tag that loses any address bit shows up at once. Loads are
// checked against a shadow copy, and so is the whole memory at the end.
module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg reset = 1;

    reg         rd_req = 0, wr_req = 0;
    reg  [22:0] rd_addr = 0, wr_addr = 0;
    reg  [15:0] wr_data = 0;
    wire        rd_ack, wr_ack, m_req, m_we, idle;
    wire [15:0] rd_data, hits, misses;
    wire [20:0] m_addr;
    wire [31:0] m_wdata;
    wire [3:0]  m_wbe;
    reg         m_ack = 0, m_rvalid = 0, m_done = 0;
    reg  [31:0] m_rdata = 0;
    l1_cache dut (.*);

    // ---- memory: only the 6 pages exist, 1K words each ----
    function automatic [22:0] page(input integer p);
        case (p) 0: page = 23'h000000; 1: page = 23'h010000; 2: page = 23'h000100;   // one bit apart
                 3: page = 23'h400000; 4: page = 23'h7f0000; default: page = 23'h7fff00; endcase
    endfunction
    reg [31:0] mem [0:(1<<21)-1];
    integer k, b;
    initial for (k = 0; k < 6; k = k + 1)
        for (b = 0; b < 64; b = b + 1) mem[(page(k) >> 2) + b] = $random;
    initial forever begin : memory
        @(posedge clk);
        if (m_req) begin
            repeat ($urandom % 6) @(posedge clk);
            m_ack <= 1; @(posedge clk); m_ack <= 0;
            repeat (2 + $urandom % 4) @(posedge clk);
            if (m_we) begin
                for (b = 0; b < 4; b = b + 1) if (m_wbe[b]) mem[m_addr][8*b +: 8] = m_wdata[8*b +: 8];
            end else for (b = 0; b < 4; b = b + 1) begin
                m_rvalid <= 1; m_rdata <= mem[{m_addr[20:2], b[1:0]}]; @(posedge clk);
            end
            m_rvalid <= 0; m_done <= 1; @(posedge clk); m_done <= 0;
        end
    end

    // ---- traffic ----
    reg [15:0] shadow [0:(1<<22)-1];     // by halfword
    integer fails = 0, n_ld = 0, n_st = 0, i, j;
    function automatic [22:0] pick(input integer unused);
        pick = page($urandom % 6) + 23'd16 * ($urandom % 3) + 23'd2 * ($urandom % 8);
    endfunction
    initial begin : loads
        reg [15:0] want;
        for (i = 0; i < 6; i = i + 1)
            for (j = 0; j < 128; j = j + 1)
                shadow[(page(i) >> 1) + j] = mem[(page(i) >> 2) + j/2][16*(j%2) +: 16];
        repeat (3) @(posedge clk);
        reset <= 0;
        while (n_ld < 6000) begin
            repeat ($urandom % 3) @(posedge clk);
            // (a store to the very halfword being loaded is a race: skip it)
            #1 rd_addr = pick(0);
            while (wr_req && wr_addr == rd_addr) rd_addr = pick(0);
            rd_req = 1; want = shadow[rd_addr >> 1];
            @(posedge clk);
            while (!rd_ack) @(posedge clk);
            if (rd_data !== want) begin
                fails = fails + 1;
                if (fails < 6) $display("  load %h: got %h, want %h", rd_addr, rd_data, want);
            end
            #1 rd_req = 0; n_ld = n_ld + 1;
        end
        while (!idle || wr_req) @(posedge clk);
        repeat (20) @(posedge clk);
        for (i = 0; i < 6; i = i + 1)
            for (j = 0; j < 128; j = j + 1)
                if (shadow[(page(i) >> 1) + j] !== mem[(page(i) >> 2) + j/2][16*(j%2) +: 16]) fails = fails + 1;
        $display("%0d loads (%0d hits, %0d misses), %0d stores", n_ld, hits, misses, n_st);
        if (hits < 500 || misses < 500 || n_st < 1000) begin fails = fails + 1; $display("  too few of one kind"); end
        if (fails == 0) $display("RESULT: PASS - L1: every load right across colliding pages, memory matches");
        else            $display("RESULT: FAIL - %0d problem(s)", fails);
        $finish;
    end
    initial begin : stores
        wait (!reset);
        while (n_ld < 6000) begin
            repeat ($urandom % 40) @(posedge clk);
            #2 wr_addr = pick(0); wr_data = $random;
            while (rd_req && rd_addr == wr_addr) wr_addr = pick(0);
            wr_req = 1;
            // taken in the cycle wr_ack is high
            #3 while (!wr_ack) begin @(posedge clk); #5; end
            shadow[wr_addr >> 1] = wr_data;
            @(posedge clk); #1 wr_req = 0; n_st = n_st + 1;
        end
    end
    initial begin
        repeat (2000000) @(posedge clk);
        $display("RESULT: FAIL - timeout");
        $finish;
    end
endmodule
