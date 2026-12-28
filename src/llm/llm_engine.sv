`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// The decode engine: stories15M for 8 users in step, every operation on chip.
//
// software/llm_int.py is its specification (Engine, the step model): this
// computes the same integers. It reads only the SDRAM image (weights, gains,
// tables, prompts) and its own caches, and puts out one word per user per
// position. Nothing else runs: no host, no cores.
//
// One position: the 8 users' input words -> embedding -> 6 layers of
//   norm, q k v (rotary, Hadamard, 4-bit cache), attention over the cache,
//   wo + residual, norm, w1/w3, SiLU, w2 + residual
// -> norm -> 7,000 word scores -> each user's likeliest word (or its prompt's).
//
// Where the time goes: reading the SDRAM, one 32-bit word a cycle. Each
// weight word feeds 8 users x 8 lanes of multipliers in the cycle it arrives,
// so a weight is read once per position for all users; the caches are read
// once per user. Everything else (norms, rotations, softmax, ...) works on
// one matrix row's outputs while the next row streams in, or in short passes
// between streams.
//
// Units, each a section below:
//   SR  stream router: words from the SDRAM to where they go
//   DP  datapath: 8 users x 8 lanes (matrices), or 1 user (scores, values)
//   PP  post-processor: a matrix row's 8 outputs, one user a cycle
//   HJ  head job: per head, the Hadamard rotation and the 4-bit packing
//   AU  attention: scores, softmax, the weighted sum of values, per user
//   NU  norm: RMSNorm of the residual to 8-bit inputs
//   EU  embedding: the input words' rows to the residual
//   KW  cache writer: this position's keys and values to the SDRAM
//   SQ  sequencer: the program of one position
// ============================================================================
module llm_engine (
    input  wire        clk,
    input  wire        reset,
    input  wire        start,            // pulse: run nsteps positions
    input  wire [7:0]  nsteps,
    output reg         running,

    // llm_sdram.sv
    input  wire        sd_busy,
    output reg         rd_go,
    output reg  [20:0] rd_addr,
    output reg  [18:0] rd_len,
    input  wire        rd_valid,
    input  wire [31:0] rd_data,
    output reg         wr_go,
    output reg  [20:0] wr_addr,
    output reg  [18:0] wr_len,
    input  wire        wr_next,
    output wire [31:0] wr_data,
    output wire [3:0]  wr_be,

    // each user's word for the next position, as it is chosen
    output reg         tok_valid,
    output reg  [2:0]  tok_user,
    output reg  [12:0] tok_row,
    output reg  [7:0]  tok_pos,

    // checkpoints, for the testbench to compare memories with the model
    output reg         ckpt,
    output reg  [7:0]  ckpt_id,
    output reg  [7:0]  ckpt_pos
);
`include "llm_layout.svh"
    localparam U = 8, D = 288, F = 768, H = 6, COMMON = 3584, VOCAB = 7000;
    localparam integer XLIM = (1 << 17) - 1, QK_LIM = (1 << 12) - 1, H_LIM = (1 << 17) - 1;
    localparam integer DIFF_LIM = (1 << 17) - 1;
    genvar gu, gq;

    // ------------------------------------------------------------------
    // fixed tables
    // ------------------------------------------------------------------
    reg [16:0] rsqrt_rom [0:255];
    reg [15:0] silu_rom  [0:1023];
    initial begin
        $readmemh("src/llm/llm_rsqrt.hex", rsqrt_rom);
        $readmemh("src/llm/llm_silu.hex", silu_rom);
    end
    function automatic [10:0] exp2_tab(input [4:0] k);
        case (k)
            0: exp2_tab = 2040;  1: exp2_tab = 1996;  2: exp2_tab = 1954;  3: exp2_tab = 1912;
            4: exp2_tab = 1871;  5: exp2_tab = 1831;  6: exp2_tab = 1791;  7: exp2_tab = 1753;
            8: exp2_tab = 1715;  9: exp2_tab = 1679; 10: exp2_tab = 1643; 11: exp2_tab = 1608;
           12: exp2_tab = 1573; 13: exp2_tab = 1539; 14: exp2_tab = 1506; 15: exp2_tab = 1474;
           16: exp2_tab = 1442; 17: exp2_tab = 1412; 18: exp2_tab = 1381; 19: exp2_tab = 1352;
           20: exp2_tab = 1323; 21: exp2_tab = 1294; 22: exp2_tab = 1267; 23: exp2_tab = 1240;
           24: exp2_tab = 1213; 25: exp2_tab = 1187; 26: exp2_tab = 1162; 27: exp2_tab = 1137;
           28: exp2_tab = 1112; 29: exp2_tab = 1088; 30: exp2_tab = 1065; default: exp2_tab = 1042;
        endcase
    endfunction
    function automatic [12:0] recip_tab(input [3:0] k);          // 2^16 / (16 + k)
        case (k)
            0: recip_tab = 4096;  1: recip_tab = 3855;  2: recip_tab = 3641;  3: recip_tab = 3449;
            4: recip_tab = 3277;  5: recip_tab = 3121;  6: recip_tab = 2979;  7: recip_tab = 2849;
            8: recip_tab = 2731;  9: recip_tab = 2621; 10: recip_tab = 2521; 11: recip_tab = 2427;
           12: recip_tab = 2341; 13: recip_tab = 2260; 14: recip_tab = 2185; default: recip_tab = 2114;
        endcase
    endfunction
    // H12 (Paley): bit a of row i is set where the entry is +1
    function automatic [11:0] h12_row(input [3:0] r);
        case (r)
            0: h12_row = 12'b111111111111;  1: h12_row = 12'b010001110110;  2: h12_row = 12'b100011101100;
            3: h12_row = 12'b000111011010;  4: h12_row = 12'b001110110100;  5: h12_row = 12'b011101101000;
            6: h12_row = 12'b111011010000;  7: h12_row = 12'b110110100010;  8: h12_row = 12'b101101000110;
            9: h12_row = 12'b011010001110; 10: h12_row = 12'b110100011100; default: h12_row = 12'b101000111010;
        endcase
    endfunction
    localparam NDSP = 8;                 // users 0..NDSP-1 multiply in DSP blocks, the rest in LUTs
    // Clips by the bits above the limit, not by comparator chains: to +-(2^k - 1), and to [-2^k, 2^k - 1]
    function automatic signed [47:0] clip_sym(input signed [47:0] v, input integer k);
        reg hi_any, hi_all, lo_any;
        integer b;
        begin
            hi_any = 1'b0; hi_all = 1'b1; lo_any = 1'b0;
            for (b = 0; b < 47; b = b + 1)
                if (b >= k) begin hi_any = hi_any | v[b]; hi_all = hi_all & v[b]; end
                else lo_any = lo_any | v[b];
            if (!v[47] && hi_any) clip_sym = (48'sd1 <<< k) - 48'sd1;
            else if (v[47] && (!hi_all || !lo_any)) clip_sym = 48'sd1 - (48'sd1 <<< k);
            else clip_sym = v;
        end
    endfunction
    function automatic signed [47:0] sat_tc(input signed [47:0] v, input integer k);
        reg hi_any, hi_all;
        integer b;
        begin
            hi_any = 1'b0; hi_all = 1'b1;
            for (b = 0; b < 47; b = b + 1) if (b >= k) begin hi_any = hi_any | v[b]; hi_all = hi_all & v[b]; end
            if (!v[47] && hi_any) sat_tc = (48'sd1 <<< k) - 48'sd1;
            else if (v[47] && !hi_all) sat_tc = -(48'sd1 <<< k);
            else sat_tc = v;
        end
    endfunction
    // x * k for a constant k, as shifts and adds: address arithmetic takes no DSP block
    function automatic [20:0] mulk(input [20:0] x, input [20:0] k);
        integer b;
        begin
            mulk = 0;
            for (b = 0; b < 21; b = b + 1) if (k[b]) mulk = mulk + (x << b);
        end
    endfunction

    // Rounding is the spec's rshift: v / 2^s rounded half up, done as a shift by s - 1,
    // plus 1, and a shift by 1. The shifts below have the widths and ranges their
    // operands have (llm_int.py checks the ranges); none is a general 48-bit shifter.

    // ------------------------------------------------------------------
    // memories. In none of them is a word read in the cycle it is written
    // (double buffers, and passes that follow each other), so no_rw_check:
    // the block RAMs need no bypass logic for that.
    // ------------------------------------------------------------------
    // XB: the inputs of the next matrix, per user: entry w = inputs 8w..8w+7.
    // Region 0 (entries 0..35) for D inputs, region 1 (128..223) for w2's F.
    // One write port for all users, written a byte (or 4) at a time.
    reg  [7:0]  xb_raddr;
    wire [63:0] xb_q [0:U-1];
    reg  [U-1:0] xb_we;
    reg  [7:0]  xb_waddr;
    reg  [7:0]  xb_be;
    reg  [63:0] xb_wdata;
    generate for (gu = 0; gu < U; gu = gu + 1) begin : xbm
        (* no_rw_check *) reg [63:0] mem [0:255];
        reg [63:0] q;
        always @(posedge clk) begin
            for (int k = 0; k < 8; k = k + 1)
                if (xb_we[gu] && xb_be[k]) mem[xb_waddr][8 * k +: 8] <= xb_wdata[8 * k +: 8];
            q <= mem[xb_raddr];
        end
        assign xb_q[gu] = q;
    end endgenerate

    // RES: the residual, entry u*36 + w = 8 values of 18 bits, written a value at a time
    (* no_rw_check *) reg [143:0] res_mem [0:287];
    reg [8:0]   res_raddr, res_waddr;
    reg         res_we;
    reg [2:0]   res_lane;
    reg [17:0]  res_wval;
    reg [143:0] res_q;
    always @(posedge clk) begin
        for (int k = 0; k < 8; k = k + 1)
            if (res_we && res_lane == k) res_mem[res_waddr][18 * k +: 18] <= res_wval;
        res_q <= res_mem[res_raddr];
    end

    // QB: the queries (8 bits), entry u*36 + j, written a byte at a time
    (* no_rw_check *) reg [63:0] qb_mem [0:287];
    reg [8:0]  qb_raddr, qb_waddr;
    reg        qb_we;
    reg [2:0]  qb_byte;
    // the query's byte: s2's product >>> (SQ - 1), its low 17 bits (all the round and the 16-bit
    // result read), registered; rounded and clipped on the way into QB (the same cycle as before)
    reg [16:0] qb_wsh;
    wire [16:0] qb_wr = qb_wsh + 17'd1;
    wire signed [15:0] qb_wq = qb_wr[16:1];
    wire signed [47:0] qb_wc = clip_sym(qb_wq, 7);
    reg  [7:0]  qb_wval;                 // (a cycle after qb_wsh: QB's write is a stage after s3)
    reg         qb_we0;
    reg  [8:0]  qb_waddr0;
    reg  [2:0]  qb_byte0;
    reg [63:0] qb_q;
    always @(posedge clk) begin
        for (int k = 0; k < 8; k = k + 1)
            if (qb_we && qb_byte == k) qb_mem[qb_waddr][8 * k +: 8] <= qb_wval;
        qb_q <= qb_mem[qb_raddr];
    end

    // KVW: this position's cache rows, per user at u*128: keys (words 0..35), values
    // (36..71), and the 12 scale bytes (72..74: keys' heads 0..5, then values' 0..5)
    (* no_rw_check *) reg [31:0] kvw_mem [0:1023];
    reg [9:0]  kvw_raddr, kvw_waddr;
    reg        kvw_we;
    reg [3:0]  kvw_be;
    reg [31:0] kvw_wdata, kvw_q;
    always @(posedge clk) begin
        for (int k = 0; k < 4; k = k + 1)
            if (kvw_we && kvw_be[k]) kvw_mem[kvw_waddr][8 * k +: 8] <= kvw_wdata[8 * k +: 8];
        kvw_q <= kvw_mem[kvw_raddr];
    end

    // MS: row multipliers, 4 a word; two chunks' worth (by chunk parity)
    (* no_rw_check *) reg [31:0] ms_mem [0:511];
    reg [8:0]  ms_raddr, ms_waddr;
    reg        ms_we;
    reg [31:0] ms_wdata, ms_q;
    always @(posedge clk) begin
        if (ms_we) ms_mem[ms_waddr] <= ms_wdata;
        ms_q <= ms_mem[ms_raddr];
    end

    // CKA, CKB: two blocks read at one address. Words 0..143: the keys' channel gains
    // in A, the queries' in B (2 a word). Words 256..327: a norm's (or the embedding's)
    // gains, 4 a pair: gains 4c..4c+3 are {B, A}[256 + c].
    (* no_rw_check *) reg [31:0] cka_mem [0:511];
    (* no_rw_check *) reg [31:0] ckb_mem [0:511];
    reg [8:0]  ckq_raddr, ckq_waddr;
    reg        cka_we, ckb_we;
    reg [31:0] ckq_wdata, cka_q, ckb_q;
    always @(posedge clk) begin
        if (cka_we) cka_mem[ckq_waddr] <= ckq_wdata;
        if (ckb_we) ckb_mem[ckq_waddr] <= ckq_wdata;
        cka_q <= cka_mem[ckq_raddr];
        ckb_q <= ckb_mem[ckq_raddr];
    end
    wire [63:0] g_q = {ckb_q, cka_q};

    // this position's rotation per pair: {sin, cos}, 12 bits, 1024 = 1 (block RAM: read a cycle ahead)
    (* no_rw_check, ram_style = "block" *) reg [23:0] rot [0:23];
    reg [23:0] rot_q;

    // SCB: per position of the user being attended, the 6 heads' scores (28 bits) and
    // their values' scale bytes (which come with the keys). In the values' and the
    // output pass, words 0..35 are VACC: the weighted sum of values, 8 channels of 24 bits.
    (* no_rw_check *) reg [215:0] scb_mem [0:255];
    reg  [7:0]   scb_raddr;
    reg  [215:0] scb_q;
    reg          scb_we;
    reg  [7:0]   scb_waddr;
    reg  [215:0] scb_wdata;
    always @(posedge clk) begin
        if (scb_we) scb_mem[scb_waddr] <= scb_wdata;
        scb_q <= scb_mem[scb_raddr];
    end

    // A2B: per position, the 6 heads' value weights (8 bits)
    (* no_rw_check *) reg [47:0] a2b_mem [0:255];
    reg [7:0]  a2b_raddr, a2b_waddr;
    reg        a2b_we;
    reg [47:0] a2b_wdata, a2b_q;
    always @(posedge clk) begin
        if (a2b_we) a2b_mem[a2b_waddr] <= a2b_wdata;
        a2b_q <= a2b_mem[a2b_raddr];
    end

    // TB: per head and user, the 12 groups of 4 after H4 (two heads' worth)
    (* no_rw_check *) reg [63:0] tb_mem [0:255];           // buffer 1 at 128
    reg [7:0]  tb_raddr, tb_waddr;
    reg        tb_we;
    reg [63:0] tb_wdata, tb_q;
    always @(posedge clk) begin
        if (tb_we) tb_mem[tb_waddr] <= tb_wdata;
        tb_q <= tb_mem[tb_raddr];
    end

    // VHB: per head and user, the 48 values as they come out of the matrix (two heads' worth)
    (* no_rw_check *) reg [15:0] vhb_mem [0:1023];         // buffer 1 at 512
    reg [9:0]  vhb_raddr, vhb_waddr;
    reg        vhb_we;
    reg [15:0] vhb_wdata, vhb_q;
    always @(posedge clk) begin
        if (vhb_we) vhb_mem[vhb_waddr] <= vhb_wdata;
        vhb_q <= vhb_mem[vhb_raddr];
    end

    // KHB: one user's 48 keys after the gain, for the two passes of the 4-bit packing
    (* no_rw_check, ram_style = "block" *) reg [15:0] khb_mem [0:47];
    reg [5:0]  khb_raddr, khb_waddr;
    reg        khb_we;
    reg [15:0] khb_wdata, khb_q;
    always @(posedge clk) begin
        if (khb_we) khb_mem[khb_waddr] <= khb_wdata;
        khb_q <= khb_mem[khb_raddr];
    end

    // EBUF: one input word's row (72 words of int8, 4 a word; or 36 of int4)
    (* no_rw_check *) reg [31:0] ebuf_mem [0:71];
    reg [6:0]  ebuf_raddr, ebuf_waddr;
    reg        ebuf_we;
    reg [31:0] ebuf_wdata, ebuf_q;
    always @(posedge clk) begin
        if (ebuf_we) ebuf_mem[ebuf_waddr] <= ebuf_wdata;
        ebuf_q <= ebuf_mem[ebuf_raddr];
    end

    // ------------------------------------------------------------------
    // state shared by the units
    // ------------------------------------------------------------------
    reg [7:0]  pos, steps;
    reg [2:0]  layer;
    reg [20:0] lbase;                    // this layer's block
    reg [12:0] tok [0:U-1];              // each user's word (row) at this position
    reg [8:0]  plen [0:U-1];
    // per user, in LUT RAM: the residual's sum of squares (for the next norm); the best score and its word
    reg [43:0] ss [0:U-1];
    reg signed [31:0] best [0:U-1];
    reg [12:0] arg [0:U-1];
    // the layer's header (bytes)
    reg [7:0] shk, shv, shq, shwo, shg, shw, shw2, n1s2, n2s2;
    reg signed [7:0] EK, EV;
    reg [7:0] n3s2, shc, shr, shec, sher;
    reg [15:0] kap [0:H-1];
    reg [15:0] go_ [0:H-1];

    // ------------------------------------------------------------------
    // SR: the stream router
    // ------------------------------------------------------------------
    localparam SR_NONE = 4'd0, SR_HDR = 4'd1, SR_FHDR = 4'd2, SR_G = 4'd3, SR_CK = 4'd4, SR_CQ = 4'd5,
               SR_KG = 4'd6, SR_ROT = 4'd7, SR_PLEN = 4'd8, SR_PROMPT = 4'd9, SR_MAT = 4'd10,
               SR_EMBM = 4'd11, SR_EMB = 4'd12, SR_K = 4'd14, SR_V = 4'd15;
    reg [3:0]  sr_mode;
    reg [15:0] sr_oh;                    // sr_mode, one-hot: what the stream's logic tests
    reg [18:0] sr_n;                     // words delivered so far
    reg [18:0] sr_len;
    wire       sr_done = (sr_n == sr_len);
    reg [1:0]  sr_prompt_half;           // which half of the prompt word
    reg [1:0]  sr_m_byte;                // EMBM: which byte
    reg [12:0] sr_prompt_row;
    reg        sr_emb8;                  // EMB: an int8 row (low and high nibble words, to bytes)
    reg [31:0] sr_lo, sr_hi4;            // ... a pair's low nibbles; its bytes 4..7
    reg        sr_flush;                 // ... the last 4 bytes are still to be written
    reg [47:0] sr_ks;                    // K: the keys' scales of the position streaming in
    reg [15:0] sr_vs_lo;
    reg [47:0] vs_buf0, vs_buf1;         // the values' scales, by position parity
    reg [7:0]  d0_ks;

    // the matrix walk
    reg [12:0] mat_rows;                 // rows in the matrix
    reg [6:0]  mat_rw;                   // words per row
    reg [6:0]  mat_rwm1;                 // and one fewer
    // the SDRAM's words, registered at the engine's edge: the controller's capture registers sit by
    // the pins, the stream's logic across the chip (a stream ends a cycle later: a cycle a stream)
    reg        rv;
    reg [31:0] rdw;
    always @(posedge clk) begin rv <= rd_valid && !reset; rdw <= rd_data; end
    reg        mw_in_m;                  // in a chunk's multipliers
    reg [8:0]  mw_m;                     // ... word
    reg [8:0]  mw_mlen;
    reg [12:0] mw_row;
    reg [10:0] mw_crow;                  // rows left in the chunk
    // the headers', kv gains' and prompt lengths' words, written a cycle after they come, from
    // registered copies of the word, its number and the mode: their decode and its long enable
    // wires get a cycle each. They are read only after their stream, whose end the sequencer
    // sees two cycles after the last word (q_ready is registered).
    reg        hw_v, hw_hdr, hw_fhdr, hw_kg, hw_plen, hw_vs, hw_vs1, hw_embm, hw_k0, hw_k1;
    reg [1:0]  hw_mb;
    reg [31:0] hw_d;
    reg [2:0]  hw_n;
    always @(posedge clk) begin
        hw_v <= rv && !rd_go && !reset; hw_d <= rdw; hw_n <= sr_n[2:0];
        hw_hdr <= sr_oh[SR_HDR]; hw_fhdr <= sr_oh[SR_FHDR]; hw_kg <= sr_oh[SR_KG]; hw_plen <= sr_oh[SR_PLEN];
        hw_vs <= sr_oh[SR_K] && cw_j == 2; hw_vs1 <= cw_t[0];
        hw_k0 <= sr_oh[SR_K] && cw_j == 0; hw_k1 <= sr_oh[SR_K] && cw_j == 1;
        hw_embm <= sr_oh[SR_EMBM]; hw_mb <= sr_m_byte;
        if (hw_v) begin
            // header: bytes 0..16 of the layer's block (the fixed shifts are not kept)
            if (hw_hdr) begin
                case (hw_n)
                    3'd0: begin shk <= hw_d[7:0]; shv <= hw_d[15:8]; shq <= hw_d[23:16]; shwo <= hw_d[31:24]; end
                    3'd1: begin shg <= hw_d[7:0]; shw <= hw_d[15:8]; shw2 <= hw_d[23:16]; end
                    3'd2: begin n1s2 <= hw_d[7:0]; n2s2 <= hw_d[23:16]; end
                    3'd3: EK <= hw_d[31:24] - 8'd16;
                    3'd4: EV <= hw_d[7:0] - 8'd16;
                    default: ;
                endcase
            end
            // (FHDR is 4 words, KG 8: a word's low bits are enough)
            if (hw_fhdr && hw_n[1:0] == 0) begin n3s2 <= hw_d[15:8]; shc <= hw_d[23:16]; shr <= hw_d[31:24]; end
            if (hw_fhdr && hw_n[1:0] == 1) begin shec <= hw_d[7:0]; sher <= hw_d[15:8]; end
            // kap at words 0..2, Go at 4..6
            if (hw_kg)
                for (int k = 0; k < 3; k = k + 1) begin
                    if (hw_n == k) begin kap[2 * k] <= hw_d[15:0]; kap[2 * k + 1] <= hw_d[31:16]; end
                    if (hw_n == k + 4) begin go_[2 * k] <= hw_d[15:0]; go_[2 * k + 1] <= hw_d[31:16]; end
                end
            if (hw_plen) begin plen[2 * hw_n[1:0]] <= hw_d[8:0]; plen[2 * hw_n[1:0] + 1] <= hw_d[24:16]; end
            // a key row's word 2: its position's value scales (read at the position's last score, 40+ cycles on)
            if (hw_k0) sr_ks[31:0] <= hw_d;
            if (hw_k1) begin sr_ks[47:32] <= hw_d[15:0]; sr_vs_lo <= hw_d[31:16]; end
            if (hw_vs) begin if (hw_vs1) vs_buf1 <= {hw_d, sr_vs_lo}; else vs_buf0 <= {hw_d, sr_vs_lo}; end
            if (hw_embm) eu_M <= hw_d[8 * hw_mb +: 8];
        end
    end
    // the next chunk's rows and multiplier words, registered from the rows left after this one
    // (mw_rem = mat_rows - mw_row - 1; it changes once a row, 36 or more cycles apart), and the
    // first chunk's from mat_rows (set 2+ cycles before the stream's rd_go)
    reg [12:0] mw_rem;
    reg [10:0] mw_nxt_crow, mt_crow0;
    reg [8:0]  mw_nxt_mlen, mt_mlen0;
    reg [12:0] mt_rem0;
    always @(posedge clk) begin
        mw_nxt_crow <= (mw_rem > CHUNK) ? CHUNK : mw_rem[10:0];
        mw_nxt_mlen <= ((((mw_rem > CHUNK) ? CHUNK : mw_rem) + 13'd15) >> 2) & 9'h1fc;
        mt_crow0 <= (rqm_rows > CHUNK) ? CHUNK : rqm_rows[10:0];   // (the request's: held through its stream)
        mt_mlen0 <= (((rqm_rows > CHUNK) ? CHUNK : rqm_rows[10:0]) + 11'd15) >> 2 & 9'h1fc;
        mt_rem0 <= rqm_rows - 13'd1;
    end
    reg [6:0]  mw_w;                     // word within the row
    // the cache walks (keys, values): position, word within it, head and word within the head
    reg [7:0]  cw_t;
    reg [5:0]  cw_j;
    reg [2:0]  sr_h, sr_c;

    // DP inputs (stage 0)
    reg        d0_v, d0_first, d0_last;
    reg [6:0]  d0_w;
    reg [12:0] d0_row;
    reg [31:0] d0_word;
    // loaded every cycle: d0_v, and ms_we, say when they hold a word
    always @(posedge clk) begin
        d0_word <= rdw; d0_w <= mw_w; d0_row <= mw_row;
        d0_t <= cw_t; d0_j <= sr_oh[SR_K] ? cw_j - 6'd3 : cw_j; d0_h <= sr_h; d0_ks <= sr_ks[8 * sr_h +: 8];
        d0_first <= sr_oh[SR_K] ? (sr_c == 0) : sr_oh[SR_V] ? (cw_t == 0) : (mw_w == 0);
        ckq_wdata <= rdw; ckq_waddr <= sr_oh[SR_G] ? {1'b1, sr_n[8:1]} : sr_n[8:0];
        d0_last <= (sr_oh[SR_K] || sr_oh[SR_V]) ? (sr_c == 5) : (mw_w == mat_rwm1);
        ms_waddr <= {mw_row[10], mw_m[7:0]}; ms_wdata <= rdw;
    end
    reg [7:0]  d0_t;
    reg [5:0]  d0_j;
    reg [2:0]  d0_h;                     // keys, values: the head of the word

    // the attention's user, and where its queries are
    reg [2:0]  au_u;

    // the embedding's M byte
    reg [7:0]  eu_M;

    always @(posedge clk) begin
        d0_v <= 1'b0;
        ms_we <= 1'b0; cka_we <= 1'b0; ckb_we <= 1'b0; ebuf_we <= 1'b0;
        // mw_mlen is read only while the multipliers come in (mw_in_m): outside, it follows the next
        // chunk's, so it holds what the chunk's end gave it before (its enable one LUT, not the row's
        // end); a stream's start loads its first chunk's, below
        if (!mw_in_m) mw_mlen <= mw_nxt_mlen;
        if (rd_go) begin
            sr_n <= 0; sr_len <= rd_len;
            mw_in_m <= 1'b1; mw_m <= 0; mw_row <= 0; mw_w <= 0;
            mw_crow <= mt_crow0; mw_mlen <= mt_mlen0; mw_rem <= mt_rem0;
            cw_t <= 0; cw_j <= 0; sr_h <= 0; sr_c <= 0;
        end else if (rv) begin
            sr_n <= sr_n + 19'd1;
            // (the headers, kv gains and prompt lengths: below, a cycle late)
            // 16-bit gains: word k (gains 2k, 2k+1) to A (k even) or B (k odd), at 256 + k/2
            if (sr_oh[SR_G]) begin
                cka_we <= !sr_n[0]; ckb_we <= sr_n[0];
            end
            if (sr_oh[SR_CK]) cka_we <= 1'b1;
            if (sr_oh[SR_CQ]) ckb_we <= 1'b1;
            if (sr_oh[SR_ROT]) rot[sr_n[4:0]] <= {rdw[27:16], rdw[11:0]};
            if (sr_oh[SR_PROMPT]) sr_prompt_row <= sr_prompt_half[0] ? rdw[28:16] : rdw[12:0];
            // (SR_EMBM's byte, the input word's multiplier: a cycle late, below)
            if (sr_oh[SR_EMB]) begin
                if (!sr_emb8) begin ebuf_we <= 1'b1; ebuf_waddr <= sr_n[6:0]; ebuf_wdata <= rdw; end
                else if (!sr_n[0]) begin
                    // a pair's low nibbles; the last pair's bytes 4..7 go now
                    sr_lo <= rdw;
                    if (sr_n != 0) begin ebuf_we <= 1'b1; ebuf_waddr <= sr_n[6:0] - 7'd1; ebuf_wdata <= sr_hi4; end
                end else begin
                    // its high nibbles: bytes 0..3 now, 4..7 with the next word
                    ebuf_we <= 1'b1; ebuf_waddr <= sr_n[6:0] - 7'd1;
                    for (int k = 0; k < 4; k = k + 1) begin
                        ebuf_wdata[8 * k +: 8] <= {rdw[4 * k +: 4], sr_lo[4 * k +: 4]};
                        sr_hi4[8 * k +: 8] <= {rdw[16 + 4 * k +: 4], sr_lo[16 + 4 * k +: 4]};
                    end
                    if (sr_n + 19'd1 == sr_len) sr_flush <= 1'b1;
                end
            end
            if (sr_oh[SR_K]) begin
                // a position: words 0..2 its scale bytes (keys' heads 0..5, values' 0..5), 3..38 its keys
                // (words 0..2, the scales: a cycle late, below; word 3, the first key, comes after)
                // (word 2, the values' scales: a cycle late, below)
                if (cw_j >= 3) begin
                    d0_v <= 1'b1;
                    sr_c <= (sr_c == 5) ? 3'd0 : sr_c + 3'd1;
                    if (sr_c == 5) sr_h <= (sr_h == 5) ? 3'd0 : sr_h + 3'd1;
                end
                if (cw_j == 38) begin cw_j <= 0; cw_t <= cw_t + 8'd1; end else cw_j <= cw_j + 6'd1;
            end
            if (sr_oh[SR_V]) begin
                d0_v <= 1'b1;
                sr_c <= (sr_c == 5) ? 3'd0 : sr_c + 3'd1;
                if (sr_c == 5) sr_h <= (sr_h == 5) ? 3'd0 : sr_h + 3'd1;
                if (cw_j == 35) begin cw_j <= 0; cw_t <= cw_t + 8'd1; end else cw_j <= cw_j + 6'd1;
            end
            if (sr_oh[SR_MAT]) begin
                if (mw_in_m) begin
                    ms_we <= 1'b1;
                    mw_m <= mw_m + 9'd1;
                    if (mw_m == mw_mlen - 1) mw_in_m <= 1'b0;
                end else begin
                    d0_v <= 1'b1;
                    if (mw_w == mat_rwm1) begin
                        mw_w <= 0;
                        mw_row <= mw_row + 13'd1; mw_rem <= mw_rem - 13'd1;
                        if (mw_crow == 1) begin
                            // the chunk is done: the next one's multipliers come first
                            mw_in_m <= 1'b1; mw_m <= 0;
                            mw_crow <= mw_nxt_crow;
                        end else mw_crow <= mw_crow - 11'd1;
                    end else mw_w <= mw_w + 7'd1;
                end
            end
        end else if (sr_flush) begin
            ebuf_we <= 1'b1; ebuf_waddr <= sr_n[6:0] - 7'd1; ebuf_wdata <= sr_hi4; sr_flush <= 1'b0;
        end
        if (reset) begin
            sr_n <= 0; sr_len <= 0; sr_flush <= 1'b0;
        end      // (last: only what it names is reset)
    end

    // ------------------------------------------------------------------
    // DP: the datapath. 8 users x 8 lanes for a matrix; user 0's lanes for
    // the scores (queries from QB) and the weighted sum (weights from A2B).
    // A weight word is 8 nibbles, lane j's at bits 4j..4j+3, for inputs 8w'..8w'+7
    // (XB entry w'). int4: w' = w. int8 rows come as pairs of words, the low
    // nibbles (unsigned) then the high (signed), w' = w/2: a high word's sum
    // counts 16 times. Users 0..NDSP-1 multiply in DSP blocks; the others by
    // bit planes in LUTs: for weight bit b, the sum of the inputs whose lane has
    // it set, even and odd lanes apart, then sum_b c_b (E_b + O_b) with
    // c = 1, 2, 4, -8 (+8 for a word of low nibbles).
    // ------------------------------------------------------------------
    localparam K_MAT = 2'd0, K_SC = 2'd1, K_OUT = 2'd2;
    reg [1:0]  dp_kind;
    reg        dp_int8;
    reg        dp_region;                // XB region: 0 (D inputs) or 1 (w2's)
    // stage 0 -> 1: memory reads
    always @(*) begin
        xb_raddr  = (dp_region ? 8'd128 : 8'd0) + (dp_int8 ? {2'b0, d0_w[6:1]} : {1'b0, d0_w});
    end
    reg        d1_v, d1_first, d1_last;
    reg [6:0]  d1_w;
    reg [12:0] d1_row;
    reg [31:0] d1_word;
    reg [7:0]  d1_t;
    reg [5:0]  d1_j;
    reg [7:0]  d1_ks;
    reg [2:0]  d1_h, d2_h, d3_h, d3s_h, d4_h, res_h;
    always @(posedge clk) begin
        d1_v <= d0_v && !reset;
        d1_first <= d0_first; d1_last <= d0_last; d1_w <= d0_w; d1_row <= d0_row; d1_word <= d0_word;
        d1_t <= d0_t; d1_j <= d0_j; d1_ks <= d0_ks;
        d1_h <= d0_h; d2_h <= d1_h; d3_h <= d2_h; d3s_h <= d3_h; d4_h <= d3s_h;
    end
    // stage 1 -> 2: each lane's weight and inputs
    reg        d2_v, d2_first, d2_last, d2_hi, d2_lo8;
    reg [12:0] d2_row;
    reg [7:0]  d2_t;
    reg [5:0]  d2_j;
    reg [7:0]  d2_ks;                    // the key scale byte of this head (scores)
    reg [31:0] nb2;                      // the weight word
    // the DSP users' weights (a nibble, signed unless a low nibble of int8) and inputs (user 0's
    // weighted sum: u8), as they go into stage 2: the multipliers' A and B registers take them
    reg  [8 * 9 - 1:0]        w2_df;
    reg  [NDSP * 8 * 9 - 1:0] x2_df;
    reg signed [7:0] xs2 [0:U-1][0:7];
    wire       d1_lo8 = dp_int8 && !d1_w[0];
    // the softmax weight of d1's head, selected at d0 (a2b_q holds d0's position's 6 heads)
    wire [63:0] a2b_pad = {16'd0, a2b_q};
    reg  [7:0]  a2b_sel;
    always @(posedge clk) a2b_sel <= a2b_pad[8 * d0_h +: 8];
    always @(posedge clk) begin
        d2_v <= d1_v && !reset;
        d2_first <= d1_first; d2_last <= d1_last; d2_row <= d1_row; d2_t <= d1_t; d2_j <= d1_j; d2_ks <= d1_ks;
        d2_hi <= dp_int8 && d1_w[0]; d2_lo8 <= d1_lo8;
        nb2 <= d1_word;
        for (int j = 0; j < 8; j = j + 1)
            for (int i = NDSP; i < U; i = i + 1) xs2[i][j] <= xb_q[i][8 * j +: 8];
    end
    always @(*) begin
        w2_df = 0; x2_df = 0;
        for (int j = 0; j < 8; j = j + 1) begin
            // 5 bits, sign-extended to 9
            w2_df[9 * j +: 9] = {{4{d1_lo8 ? 1'b0 : d1_word[4 * j + 3]}}, d1_lo8 ? 1'b0 : d1_word[4 * j + 3], d1_word[4 * j +: 4]};
            if (dp_kind == K_SC) x2_df[9 * j +: 9] = {qb_q[8 * j + 7], qb_q[8 * j +: 8]};
            else if (dp_kind == K_OUT) begin
                x2_df[9 * j +: 9] = {1'b0, a2b_sel};
            end else x2_df[9 * j +: 9] = {xb_q[0][8 * j + 7], xb_q[0][8 * j +: 8]};
            for (int i = 1; i < NDSP; i = i + 1) x2_df[9 * (8 * i + j) +: 9] = {xb_q[i][8 * j + 7], xb_q[i][8 * j +: 8]};
        end
    end
    // stage 2 -> 3: products (DSP users), gated sums (the others)
    function automatic signed [9:0] gsum4(input [3:0] on, input signed [7:0] a, input signed [7:0] b,
                                          input signed [7:0] c, input signed [7:0] d);
        gsum4 = (on[0] ? a : 8'sd0) + (on[1] ? b : 8'sd0) + (on[2] ? c : 8'sd0) + (on[3] ? d : 8'sd0);
    endfunction
    // the products: on the board, MULT9X9s whose A, B and output registers are stage 2's weights and
    // inputs and stage 3's products (AREG, BREG, OUT_REG), so those 1,500 flops, and the output's
    // pass-through LUTs, are not in the fabric, and the wires to and from a multiplier get a cycle
    // each; in simulation, the same three registers here
    wire [NDSP * 8 * 18 - 1:0] p3_flat;
`ifdef SYNTH
    // (user 0's inputs come through a mux, the queries, a head's softmax weight (a register,
    // a2b_sel) or XB, on dp_kind: one LUT, into the multipliers' B registers as the others')
    genvar gpi, gpj;
    for (gpi = 0; gpi < NDSP; gpi = gpi + 1) begin : pu
        for (gpj = 0; gpj < 8; gpj = gpj + 1) begin : pj
            MULT9X9 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0),
                      .BSIGN_REG(1'b0), .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) m (
                .A(w2_df[9 * gpj +: 9]), .B(x2_df[9 * (8 * gpi + gpj) +: 9]),
                .SIA(9'd0), .SIB(9'd0),
                .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0), .CE(1'b1), .CLK(clk), .RESET(1'b0),
                .DOUT(p3_flat[18 * (8 * gpi + gpj) +: 18]), .SOA(), .SOB());
        end
    end
`else
    reg  [8 * 9 - 1:0]        w2_q;
    reg  [NDSP * 8 * 9 - 1:0] x2_q;
    reg  [NDSP * 8 * 18 - 1:0] p3_q;
    always @(posedge clk) begin
        w2_q <= w2_df; x2_q <= x2_df;
        for (int i = 0; i < NDSP; i = i + 1)
            for (int j = 0; j < 8; j = j + 1)
                p3_q[18 * (8 * i + j) +: 18] <= $signed(w2_q[9 * j +: 9]) * $signed(x2_q[9 * (8 * i + j) +: 9]);
    end
    assign p3_flat = p3_q;
`endif
    reg signed [13:0] p3 [0:NDSP-1][0:7];
    reg signed [13:0] p3s0 [0:7];        // user 0's products at stage 3s, for VACC
    always @(posedge clk) for (int j = 0; j < 8; j = j + 1) p3s0[j] <= p3[0][j];
    always @(*) for (int i = 0; i < NDSP; i = i + 1) for (int j = 0; j < 8; j = j + 1) p3[i][j] = p3_flat[18 * (8 * i + j) +: 14];
    reg signed [9:0]  pe3 [0:U-1][0:3];
    reg signed [9:0]  po3 [0:U-1][0:3];
    reg        d3_v, d3_first, d3_last, d3_hi, d3_lo8;
    reg [12:0] d3_row;
    reg [7:0]  d3_t;
    reg [5:0]  d3_j;
    reg [7:0]  d3_ks;
    always @(posedge clk) begin
        d3_v <= d2_v && !reset;
        d3_first <= d2_first; d3_last <= d2_last; d3_row <= d2_row; d3_t <= d2_t; d3_j <= d2_j; d3_ks <= d2_ks;
        d3_hi <= d2_hi; d3_lo8 <= d2_lo8;

        for (int i = NDSP; i < U; i = i + 1)
            for (int b = 0; b < 4; b = b + 1) begin
                pe3[i][b] <= gsum4({nb2[24 + b], nb2[16 + b], nb2[8 + b], nb2[b]}, xs2[i][0], xs2[i][2], xs2[i][4], xs2[i][6]);
                po3[i][b] <= gsum4({nb2[28 + b], nb2[20 + b], nb2[12 + b], nb2[4 + b]}, xs2[i][1], xs2[i][3], xs2[i][5], xs2[i][7]);
            end
    end
    // stage 3 -> 3s: the products summed in pairs (the multipliers' outputs are a long wire away),
    // and VACC's add (its word was read at stage 3)
    reg signed [14:0] pe3s [0:NDSP-1][0:1];
    reg signed [14:0] po3s [0:NDSP-1][0:1];
    reg signed [16:0] ev3s [0:U-1];
    reg signed [16:0] od3s [0:U-1];
    reg        d3s_v, d3s_first, d3s_last, d3s_hi;
    reg [12:0] d3s_row;
    reg [7:0]  d3s_t;
    reg [5:0]  d3s_j;
    reg [7:0]  d3s_ks;
    always @(posedge clk) begin
        d3s_v <= d3_v && !reset;
        d3s_first <= d3_first; d3s_last <= d3_last; d3s_row <= d3_row; d3s_t <= d3_t; d3s_j <= d3_j; d3s_ks <= d3_ks;
        d3s_hi <= d3_hi;
        for (int i = 0; i < NDSP; i = i + 1) begin
            pe3s[i][0] <= p3[i][0] + p3[i][2]; pe3s[i][1] <= p3[i][4] + p3[i][6];
            po3s[i][0] <= p3[i][1] + p3[i][3]; po3s[i][1] <= p3[i][5] + p3[i][7];
        end
        for (int i = NDSP; i < U; i = i + 1) begin
            ev3s[i] <= pe3[i][0] + (pe3[i][1] <<< 1) + (pe3[i][2] <<< 2) + (d3_lo8 ? (pe3[i][3] <<< 3) : -(pe3[i][3] <<< 3));
            od3s[i] <= po3[i][0] + (po3[i][1] <<< 1) + (po3[i][2] <<< 2) + (d3_lo8 ? (po3[i][3] <<< 3) : -(po3[i][3] <<< 3));
        end
    end
    // stage 3s -> 4: even and odd lanes summed apart
    reg signed [16:0] ev4 [0:U-1];
    reg signed [16:0] od4 [0:U-1];
    reg        d4_v, d4_first, d4_last, d4_hi;
    reg [12:0] d4_row;
    reg [7:0]  d4_t;
    reg [5:0]  d4_j;
    reg [7:0]  d4_ks;
    reg [191:0] vacc_new;                // VACC[j] + user 0's 8 products, written at stage 4
    // VACC[j] as read (at d3; a row's word j is 36 words after the last row's, written at d4), or 0
    // for the first row: a register, so the add starts at a flop and not at the memory
    reg [191:0] scb_qr;
    always @(posedge clk) scb_qr <= d3_first ? 192'd0 : scb_q[191:0];
    always @(posedge clk) begin
        d4_v <= d3s_v && !reset;
        d4_first <= d3s_first; d4_last <= d3s_last; d4_row <= d3s_row; d4_t <= d3s_t; d4_j <= d3s_j; d4_ks <= d3s_ks;
        d4_hi <= d3s_hi;
        for (int i = 0; i < NDSP; i = i + 1) begin
            ev4[i] <= pe3s[i][0] + pe3s[i][1];
            od4[i] <= po3s[i][0] + po3s[i][1];
        end
        for (int i = NDSP; i < U; i = i + 1) begin ev4[i] <= ev3s[i]; od4[i] <= od3s[i]; end
        for (int j = 0; j < 8; j = j + 1)
            vacc_new[24 * j +: 24] <= $signed(scb_qr[24 * j +: 24]) + p3s0[j];
    end
    // stage 4: the word's sum, and the row's running sum
    reg signed [26:0] acc [0:U-1];
    reg        res_v;                    // acc holds a finished row (matrix) or head (scores)
    reg [12:0] res_row;
    reg [7:0]  res_t;
    reg [5:0]  res_j;
    reg [7:0]  res_ks;
    reg [9:0]  res_c;                    // qkv: the row within its block, and the block
    reg [1:0]  res_blk;
    always @(posedge clk) begin
        res_v <= d4_v && d4_last && dp_kind != K_OUT && !reset;
        // the finished row's (or head's) place: held until the next one, the PP reads it for 8+ cycles
        if (d4_v && d4_last) begin
            res_row <= d4_row; res_t <= d4_t; res_j <= d4_j; res_ks <= d4_ks; res_h <= d4_h;
            res_c   <= (d4_row >= 576) ? d4_row - 576 : (d4_row >= 288) ? d4_row - 288 : d4_row;
            res_blk <= (d4_row >= 576) ? 2'd2 : (d4_row >= 288) ? 2'd1 : 2'd0;
        end
        if (d4_v && dp_kind != K_OUT)
            for (int i = 0; i < U; i = i + 1)
                acc[i] <= (d4_first ? 27'sd0 : acc[i]) + (d4_hi ? ((ev4[i] + od4[i]) <<< 4) : (ev4[i] + od4[i]));
    end
    // the weighted sum of values (in SCB words 0..35): VACC[j] += user 0's 8 products
    // (first position: =). Read at stage 3, added at 3s, written at stage 4.
    wire dp_busy = d0_v || d1_v || d2_v || d3_v || d3s_v || d4_v || res_v;

    // ------------------------------------------------------------------
    // The shared 18 x 18 multipliers. Units that never run at the same time take turns:
    //   S0: the rotation's e c / o s, SiLU, the square (PP); the norm's lane 0 x G;
    //       the embedding's square; softmax lane 0; the output pass's low half
    //   S1: the rotation's e s / o c (PP); the norm's lane 1 x G; the embedding's (q M) Ge;
    //       softmax lane 1; the output pass's high half
    //   S2: the head job's product; the norm's lane 0 t r
    //   S3: the norm's lane 1 t r
    // Each user reads the product the cycle after its operands went in, from the multiplier's own
    // output register (on the board, every multiplier has its A, B and output registers on: no path
    // goes through a multiply).
    // ------------------------------------------------------------------
    reg  signed [17:0] m0_a, m0_b, m1_a, m1_b, m2_a, m2_b, m3_a, m3_b;
    // S0 and S1: the operands into the multipliers' A and B registers; each user's product, in the
    // output register, comes the cycle after that
    wire signed [35:0] mp0_r, mp1_r;
`ifdef SYNTH
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_s0 (
        .A(m0_a), .B(m0_b), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0),
        .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(mp0_r), .SOA(), .SOB());
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_s1 (
        .A(m1_a), .B(m1_b), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0),
        .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(mp1_r), .SOA(), .SOB());
`else
    reg  signed [17:0] m0_ar, m0_br, m1_ar, m1_br;
    reg  signed [35:0] mp0_q, mp1_q;
    always @(posedge clk) begin
        m0_ar <= m0_a; m0_br <= m0_b; m1_ar <= m1_a; m1_br <= m1_b;
        mp0_q <= m0_ar * m0_br; mp1_q <= m1_ar * m1_br;
    end
    assign mp0_r = mp0_q; assign mp1_r = mp1_q;
`endif
    // S2 and S3 take their operands into the multipliers' own registers (AREG, BREG), the products
    // into their output registers (OUT_REG): each user's product comes the cycle after its
    // operands, as for S0 and S1
    wire signed [35:0] mp2, mp3;
`ifdef SYNTH
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_s2 (
        .A(m2_a), .B(m2_b), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0),
        .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(mp2), .SOA(), .SOB());
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_s3 (
        .A(m3_a), .B(m3_b), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0),
        .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(mp3), .SOA(), .SOB());
`else
    reg  signed [17:0] m2_ar, m2_br, m3_ar, m3_br;
    reg  signed [35:0] mp2_q, mp3_q;
    always @(posedge clk) begin
        m2_ar <= m2_a; m2_br <= m2_b; m3_ar <= m3_a; m3_br <= m3_b;
        mp2_q <= m2_ar * m2_br; mp3_q <= m3_ar * m3_br;
    end
    assign mp2 = mp2_q;
    assign mp3 = mp3_q;
`endif
    wire eu_on = eu_busy || e1a_v || e1b_v || e2_v || e2b_v || e3s_v || e3b_v || e4_v;
    // whose turn it is: registered, a cycle late. Every unit's first product comes two or
    // more cycles after it starts and its last before it ends, and the next unit's long after.
    // (the order of the old priority chain: EU, NU, softmax, the output pass, then the PP by its
    // mode, which is set at its stream's issue, long before its rows), one-hot, so that S0's and
    // S1's operands are an AND-OR of the users' registers
    // The units' busy flags are registered first, so the turn is two cycles late: every unit's
    // first operands reach S0 and S1 three or more cycles after it starts (EU at e2, NU at n1b,
    // softmax at m2, the output pass at A1b), its last before it ends, and the next unit's long after.
    reg mph_eu, mph_nu, mph_sm, mph_ao, mph_res, mph_w13, mph_qkv;
    reg on_eu, on_nu, on_sm, on_ao, on_res, on_w13;
    always @(posedge clk) begin
        on_eu <= eu_on; on_nu <= nu_busy; on_sm <= sm_busy; on_ao <= ao_busy;
        on_res <= pp_mode == P_RES; on_w13 <= pp_mode == P_W13;
        mph_eu  <= on_eu;
        mph_nu  <= !on_eu && on_nu;
        mph_sm  <= !on_eu && !on_nu && on_sm;
        mph_ao  <= !on_eu && !on_nu && !on_sm && on_ao;
        mph_res <= !on_eu && !on_nu && !on_sm && !on_ao && on_res;
        mph_w13 <= !on_eu && !on_nu && !on_sm && !on_ao && on_w13;
        mph_qkv <= !on_eu && !on_nu && !on_sm && !on_ao && !on_res && !on_w13;
    end
    function automatic [17:0] on18(input s, input [17:0] x); on18 = s ? x : 18'd0; endfunction
    always @(*) begin
        // S0
        m0_a = on18(mph_eu, e4_x) | on18(mph_nu, n1b_x0) | on18(mph_sm, {1'b0, m2_diff[0]}) | on18(mph_ao, o1b_v18)
             | on18(mph_res, q3_x) | on18(mph_w13, q2c_silu) | on18(mph_qkv, q2_y13);
        m0_b = on18(mph_eu, e4_x) | on18(mph_nu, {2'b0, n1b_g0}) | on18(mph_sm, {2'b0, m2_kap[0]}) | on18(mph_ao, {8'b0, o1b_ro[9:0]})
             | on18(mph_res, q3_x) | on18(mph_w13, q2_y16) | on18(mph_qkv, rot_m0);
        // S1
        m1_a = on18(mph_eu, e2_p) | on18(mph_nu, n1b_x1) | on18(mph_sm, {1'b0, m2_diff[1]}) | on18(mph_ao, o1b_v18)
             | on18(mph_res | mph_w13 | mph_qkv, q2_y13);
        m1_b = on18(mph_eu, e2_g) | on18(mph_nu, {2'b0, n1b_g1}) | on18(mph_sm, {2'b0, m2_kap[1]}) | on18(mph_ao, {7'b0, o1b_ro[20:10]})
             | on18(mph_res | mph_w13 | mph_qkv, rot_m1);
        // S2
        if (mph_nu) begin m2_a = n3_t[0]; m2_b = $signed({1'b0, n3_r}); end
        else begin m2_a = s1r_a; m2_b = s1r_b; end
        // S3
        m3_a = n3_t[1]; m3_b = $signed({1'b0, n3_r});
    end

    // ------------------------------------------------------------------
    // PP: a finished matrix row, one user a cycle
    // ------------------------------------------------------------------
    localparam P_QKV = 3'd0, P_RES = 3'd1, P_W13 = 3'd2, P_CLS = 3'd3;
    reg [2:0]  pp_mode;
    reg [7:0]  pp_sh;                    // P_CLS: the shift
    reg [12:0] pp_base;                  // P_CLS: first word of this matrix
    reg signed [23:0] pp_acc [0:U-1];    // |acc| < 2^23 for every matrix of this model; [0] is this cycle's user
    reg [7:0]  pp_m;                     // the row's multiplier
    reg [12:0] pp_row;
    reg        pp_run;
    reg [3:0]  pp_u;
    reg [8:0]  res_pp_a, res_nu_a;
    // stages: Q1 (two products), Q1b (their sum), Q2 (shifted), Q3 (the phase's op), Q4 (write back)
    reg        q1_v, q1b_v, q2_v, q3_v, q4_v;
    reg [2:0]  q1_u, q1b_u, q2_u, q3_u, q4_u;
    wire signed [21:0] q1_lo, q1_hi;     // acc[11:0] (unsigned) * M, acc[23:12] * M: the multipliers' output registers
    // their multipliers' operands, as pp_acc[0] and pp_m will hold them: on the board the multipliers'
    // own A and B registers take them (the wire to a multiplier and the multiply get a cycle each)
    wire        pp_ld  = res_v && dp_kind == K_MAT;
    wire [23:0] ppa0_d = pp_ld ? acc[0][23:0] : (pp_run ? pp_acc[1] : pp_acc[0]);
    wire [7:0]  ppm_d  = pp_ld ? ms_q[8 * res_row[1:0] +: 8] : pp_m;
    wire signed [35:0] q1_lo_p, q1_hi_p;
`ifdef SYNTH
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_q1lo (
        .A({6'd0, ppa0_d[11:0]}), .B({10'd0, ppm_d}), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1),
        .ASEL(1'b0), .BSEL(1'b0), .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(q1_lo_p), .SOA(), .SOB());
    MULT18X18 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
                .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_q1hi (
        .A({{6{ppa0_d[23]}}, ppa0_d[23:12]}), .B({10'd0, ppm_d}), .SIA(18'd0), .SIB(18'd0), .ASIGN(1'b1), .BSIGN(1'b1),
        .ASEL(1'b0), .BSEL(1'b0), .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(q1_hi_p), .SOA(), .SOB());
`else
    reg signed [35:0] q1_lo_q, q1_hi_q;
    always @(posedge clk) begin
        q1_lo_q <= $signed({1'b0, pp_acc[0][11:0]}) * $signed({1'b0, pp_m});
        q1_hi_q <= $signed(pp_acc[0][23:12]) * $signed({1'b0, pp_m});
    end
    assign q1_lo_p = q1_lo_q;
    assign q1_hi_p = q1_hi_q;
`endif
    assign q1_lo = q1_lo_p[21:0];
    assign q1_hi = q1_hi_p[21:0];
    reg [7:0]  q1_sh, q1b_sh;
    reg [3:0]  q1b_shm1;
    reg        q1c_v;
    reg [2:0]  q1c_u;
    reg signed [32:0] q1c_t;
    reg signed [17:0] q1c_xold;
    reg signed [9:0]  q1c_g;
    reg signed [32:0] q1b_prod;
    reg signed [32:0] q2_y;
    reg signed [17:0] q2_xold;           // P_RES: the residual's value in this row's lane
    reg signed [15:0] q2_silu;
    wire signed [23:0] q3_rot_0 = mp0_r[23:0], q3_rot_1 = mp1_r[23:0];   // even channel: e c, e s; odd: o s, o c
    reg signed [17:0] q3_x;
    wire signed [31:0] q3_silu_prod = mp0_r[31:0];
    reg        q3_first;
    // per user, in LUT RAM: k/q: the even channel of a rotary pair, the group's first rotated
    // pair; w13: the gate of this output; v: the largest magnitude in the head, per buffer
    (* no_rw_check, ram_style = "block" *) reg [47:0] pecs [0:U-1];   // the even channel's {e s, e c}, plus 512 each
    reg [47:0] pecs_q;
    reg [31:0] gb [0:U-1];
    reg signed [9:0]  g13 [0:U-1];
    reg [15:0] amax_v [0:15];
    reg [15:0] q3_abs;
    reg        q3_vrow;
    // q2_y narrowed for each use (the spec's clips)
    reg        q2_o13, q2_u13, q2_o16, q2_u16, q2_o18, q2_u18, q2_o10, q2_u10;   // the clips' saturations (Q2)
    // Q2c: the clips registered (they are 8 LUTs deep), and the phase's operation a cycle later
    reg        q2c_v;
    reg [2:0]  q2c_u;
    reg signed [32:0] q2c_y;
    reg signed [12:0] q2_y13;                                    // +-QK_LIM
    reg signed [15:0] q2_y16;                                    // -32768..32767
    reg signed [17:0] q2_y18;                                    // +-XLIM
    reg signed [9:0]  q2_y10;                                    // -512..511
    reg signed [17:0] q2c_xold;
    reg signed [15:0] q2c_silu;
    wire signed [18:0] q2_xsum = q2c_xold + q2_y18;
    wire signed [47:0] q2_xc = clip_sym(q2_xsum, 17);
    always @(posedge clk) rot_q <= rot[pp_ch[5:1]];                // pp_ch is set at the row's start
    wire signed [11:0] rot_c = rot_q[11:0], rot_s = rot_q[23:12];
    // the row's place: block (qkv), channel within a head, head
    // the row's head and its channel in it: from pp_c, a copy of res_c taken at the row's start (R),
    // pp_h at R+2 and pp_ch at R+3; their first reads: rot_q at R+4 (rot_m at R+5) for Q2c at R+6,
    // pp_buf at Q2c
    reg  [9:0]  pp_c, pp_c2;
    wire [2:0]  rc_h   = (pp_c >= 240) ? 3'd5 : (pp_c >= 192) ? 3'd4 : (pp_c >= 144) ? 3'd3
                       : (pp_c >= 96) ? 3'd2 : (pp_c >= 48) ? 3'd1 : 3'd0;
    reg  [2:0]  pp_h;                    // the row's head, channel within it, block (k, v, q)
    reg  [5:0]  pp_ch;
    reg  [1:0]  pp_blk;
    wire        pp_buf = pp_h[0];
    // the PP's mode, decoded and registered by its Q4 writes (pp_mode is set at its stream's issue,
    // pp_blk at the row's start: both well before Q4)
    reg         pp_rot, pm_qkv, pm_w13, pm_cls, cls_first;
    always @(posedge clk) begin
        pm_qkv <= pp_mode == P_QKV; pm_w13 <= pp_mode == P_W13; pp_rot <= pp_mode == P_QKV && pp_blk != 2'd1;
        pm_cls <= pp_mode == P_CLS; cls_first <= pp_base == 0 && pp_row == 0;     // (Q2c is 5 cycles after pp_row's load)
    end
    always @(posedge clk) begin
        pp_h <= rc_h; pp_c2 <= pp_c;
        pp_ch <= pp_c2 - {pp_h, 5'd0} - {pp_h, 4'd0};
    end
    reg        layer_w2;                 // P_RES: this is w2 (else wo)
    reg        hj_req;
    reg [1:0]  hj_req_kind;
    reg [2:0]  hj_req_head;
    // rotation results, rounded (1024 = 1)
    // (e, o) -> (e c - o s, e s + o c), 1024 = 1, rounded
    reg  signed [11:0] rot_m0, rot_m1;
    always @(posedge clk) begin rot_m0 <= pp_ch[0] ? rot_s : rot_c; rot_m1 <= pp_ch[0] ? rot_c : rot_s; end
    always @(posedge clk) pecs_q <= pecs[q3_u];                   // for Q4
    wire [47:0] pecs_rd = pecs_q;
    // (x >>> 9) + 1 = (x + 512) >>> 9: PECS holds the even channel's products plus 512 (|e c|, |e s| <= 2^22)
    wire signed [24:0] rot_re = ($signed(pecs_rd[23:0]) - q3_rot_0) >>> 9;
    wire signed [24:0] rot_im = ($signed(pecs_rd[47:24]) + q3_rot_1) >>> 9;
    wire signed [15:0] rot_e = rot_re[16:1], rot_o = rot_im[16:1];
    // w13: silu(g) * w >> 14, clipped to 8 bits
    wire signed [18:0] silu_r = ((q3_silu_prod >>> 13) + 19'sd1) >>> 1;
    wire signed [47:0] silu_c = clip_sym(silu_r, 7);
    wire signed [7:0]  silu_b = silu_c[7:0];
    // (at Q4 only the product's bits >>> 13, its low 20, go into a register; the round and the
    // clip are at Q5, into XB's write data, as silu_b's were at Q4 into q5_silu)
    reg  [19:0] q5_spt;
    wire [19:0] q5_sr = q5_spt + 20'd1;
    wire signed [18:0] q5_sq = q5_sr[19:1];
    wire signed [47:0] q5_sc = clip_sym(q5_sq, 7);
    wire [7:0]  q5_sb = q5_sc[7:0];
    // the shared square (EU, PP; they never run together), and the sum-of-squares update
    wire signed [35:0] sq_r = mp0_r;
    reg        sq_v, sq_first, sqa_v, sqa_first;
    reg [2:0]  sqa_u;
    reg [2:0]  sq_u;
    wire signed [17:0] sq_in = e4_v ? e4_x : q3_x;
    wire [2:0] ss_ra = sq_v ? sq_u : nu_u;
    wire [43:0] ss_rd = ss[ss_ra];
    // the word scores' running best: user u's read a stage early (its next row is 36+ cycles on),
    // the compare registered (cls_take), the write a stage later
    reg signed [31:0] best_q;
    reg        cls_take;
    reg [2:0]  cls_u;
    reg signed [31:0] cls_y;
    reg [12:0] cls_arg;
    reg [8:0]  e4_ra, q3_ra;
    always @(*) begin
        // the row's multiplier word, read as the row leaves the datapath (so it is out at res_v)
        ms_raddr = (d4_v && d4_last) ? {d4_row[10], d4_row[9:2]} : {res_row[10], res_row[9:2]};
    end
    always @(posedge clk) begin
        res_we <= 1'b0; tb_we <= 1'b0; vhb_we <= 1'b0; hj_req <= 1'b0; xb_we <= 0;
        // the other writers of XB and RES, all here
        if (nu_write) begin
            xb_we[n6_u] <= 1'b1; xb_waddr <= {2'b0, n6_w}; xb_be <= 8'b11 << {n6_q, 1'b0}; xb_wdata <= {4{n6_out}};
        end
        if (ao_write) begin
            xb_we[au_u] <= 1'b1; xb_waddr <= {2'b0, o3_j}; xb_be <= 8'd1 << o3_l; xb_wdata <= {8{o3_b}};
        end
        e4_ra <= eu_u * 36 + e3b_i[8:3];                       // e4's RES word, a stage early
        q3_ra <= q2c_u * 36 + pp_row[8:3];                     // Q3's (P_RES), a stage early
        if (e4_v) begin res_we <= 1'b1; res_waddr <= e4_ra; res_lane <= e4_i[2:0]; res_wval <= e4_x; end
        // squares: EU (e4), PP (Q3, P_RES), then the sum of squares
        sqa_v <= e4_v || (q3_v && pp_mode == P_RES);
        sqa_u <= e4_v ? eu_u : q3_u;
        sqa_first <= e4_v ? (e4_i == 0) : q3_first;
        sq_v <= sqa_v; sq_u <= sqa_u; sq_first <= sqa_first;
        if (sq_v) ss[sq_u] <= (sq_first ? 44'd0 : ss_rd) + {8'd0, sq_r};
        // ---- the row
        if (res_v && dp_kind == K_MAT) begin pp_run <= 1'b1; pp_u <= 0; end
        else if (pp_run) begin
            pp_u <= pp_u + 4'd1;
            for (int i = 0; i < U - 1; i = i + 1) pp_acc[i] <= pp_acc[i + 1];
            if (pp_u == U - 1) pp_run <= 1'b0;
        end
        if (reset) pp_run <= 1'b0;      // (last: only what it names is reset)
        if (res_v && dp_kind == K_MAT) begin
            for (int i = 0; i < U; i = i + 1) pp_acc[i] <= acc[i][23:0];
            pp_m <= ms_q[8 * res_row[1:0] +: 8];
            pp_row <= res_row;
            pp_c <= res_c; pp_blk <= res_blk;
        end
        q1_v <= pp_run && !reset; q1b_v <= q1_v && !reset; q1c_v <= q1b_v && !reset; q2_v <= q1c_v && !reset; q2c_v <= q2_v && !reset;
        q3_v <= q2c_v && !reset; q4_v <= q3_v && !reset;
        // Q0 -> Q1: the products with the row's multiplier
        q1_u <= pp_u[2:0];
        res_pp_a <= pp_u[2:0] * 36 + pp_row[8:3];              // RES's word for Q1 (read at Q1, used at Q1b)
        q1_sh <= (pp_mode == P_QKV) ? (pp_blk == 0 ? shk : pp_blk == 1 ? shv : shq)
               : (pp_mode == P_W13) ? (pp_row[0] ? shw : shg)
               : (pp_mode == P_CLS) ? pp_sh : (layer_w2 ? shw2 : shwo);
        // Q1 -> Q1b: their sum
        q1b_u <= q1_u; q1b_sh <= q1_sh; q1b_shm1 <= q1_sh[3:0] - 4'd1;
        q1b_prod <= (q1_hi <<< 12) + q1_lo;
        // Q1b -> Q1c: the shift (1..16: llm_int); the residual's lane; the gate
        q1c_u <= q1b_u;
        q1c_t <= q1b_prod >>> q1b_shm1;
        q1c_xold <= res_q[18 * pp_row[2:0] +: 18];
        q1c_g <= g13[q1b_u];
        // Q1c -> Q2: the rounding; the gate's SiLU
        q2_u <= q1c_u;
        q2_y <= (q1c_t + 33'sd1) >>> 1;
        // the clips' saturations, on the value before its rounding (clip(round(t)) as compares on t:
        // clip_sym high from 2^(k+1) - 1, low to -2^(k+1); sat_tc low to -2^(k+1) - 2)
        q2_o13 <= q1c_t >= 33'sd8191;   q2_u13 <= q1c_t <= -33'sd8192;      // clip_sym(.., 12)
        q2_o16 <= q1c_t >= 33'sd65535;  q2_u16 <= q1c_t <= -33'sd65538;     // sat_tc(.., 15)
        q2_o18 <= q1c_t >= 33'sd262143; q2_u18 <= q1c_t <= -33'sd262144;    // clip_sym(.., 17)
        q2_o10 <= q1c_t >= 33'sd1023;   q2_u10 <= q1c_t <= -33'sd1026;      // sat_tc(.., 9)
        q2_xold <= q1c_xold;
        q2_silu <= silu_rom[q1c_g + 10'sd512];
        // the word scores: the user's best so far (Q2), and whether this row beats it (Q2c)
        best_q <= best[q2_u];
        cls_take <= q2c_v && pm_cls && (cls_first || q2c_y > best_q);
        cls_u <= q2c_u; cls_y <= q2c_y[31:0]; cls_arg <= pp_row + pp_base;
        if (cls_take) begin best[cls_u] <= cls_y; arg[cls_u] <= cls_arg; end
        // Q2 -> Q2c: the clips
        q2c_u <= q2_u; q2c_y <= q2_y; q2c_xold <= q2_xold; q2c_silu <= q2_silu;
        q2_y13 <= q2_o13 ? 13'sd4095 : q2_u13 ? 13'h1001 : q2_y[12:0];          // +-4095
        q2_y16 <= q2_o16 ? 16'sd32767 : q2_u16 ? 16'h8000 : q2_y[15:0];         // 32767, -32768
        q2_y18 <= q2_o18 ? 18'sd131071 : q2_u18 ? 18'h20001 : q2_y[17:0];       // +-131071
        q2_y10 <= q2_o10 ? 10'sd511 : q2_u10 ? 10'h200 : q2_y[9:0];             // 511, -512
        // Q2c -> Q3: the operation of the phase
        q3_u <= q2c_u;
        q3_first <= (pp_row == 0);
        if (q2c_v) begin
            case (pp_mode)
                P_QKV: if (pp_blk == 1) begin
                    vhb_we <= 1'b1; vhb_waddr <= {pp_buf, 9'd0} + q2c_u * 48 + pp_ch;
                    vhb_wdata <= q2_y16;
                end
                P_RES: q3_x <= q2_xc[17:0];
                P_W13: if (!pp_row[0]) g13[q2c_u] <= q2_y10;
                P_CLS: ;
                default: ;
            endcase
        end
        // Q3 -> Q4: write back
        q4_u <= q3_u;
        q3_abs <= (q2_y16 < 0) ? -q2_y16 : q2_y16; q3_vrow <= q2c_v && pp_mode == P_QKV && pp_blk == 2'd1;
        if (q3_vrow && (pp_ch == 0 || q3_abs > amax_v[{pp_buf, q3_u}])) amax_v[{pp_buf, q3_u}] <= q3_abs;
        if (q3_v) begin
            // the shared multipliers' products of Q2c's operands
            if (pp_mode == P_RES) begin
                res_we <= 1'b1; res_waddr <= q3_ra; res_lane <= pp_row[2:0]; res_wval <= q3_x;
            end
        end
        // Q4 -> Q5: write back what came from the products
        q5_tb <= 1'b0; q5_hj <= 1'b0; q5_xb <= 1'b0;
        // Q5's fields, loaded every cycle (used only with their flags)
        q5_xb_u <= q4_u; q5_xb_a <= 8'd128 + pp_row[10:4]; q5_xb_be <= 8'd1 << pp_row[3:1]; q5_spt <= q3_silu_prod >>> 13;
        q5_waddr <= {pp_buf, 7'd0} + q4_u * 12 + pp_ch[5:2]; q5_in <= {rot_o, rot_e, gb[q4_u]};
        q5_hj_kind <= pp_blk; q5_hj_head <= pp_h;
        if (q4_v) begin
            if (pp_rot) begin                                // QKV's k and q rows: the rotation
                if (!pp_ch[0]) pecs[q4_u] <= {q3_rot_1 + 24'sd512, q3_rot_0 + 24'sd512};
                else if (!pp_ch[1]) gb[q4_u] <= {rot_o, rot_e};
                else q5_tb <= 1'b1;                          // the group of 4 is complete: its H4 at Q5, into TB
            end
            if (pm_w13 && pp_row[0]) q5_xb <= 1'b1;          // the byte into XB at Q5
            // the head's last channel, after the last user: its job (at Q5, with the last TB word)
            if (pm_qkv && pp_ch == 47 && q4_u == U - 1) begin
                q5_hj <= 1'b1;
            end
        end
        if (q5_tb) begin
            tb_we <= 1'b1; tb_waddr <= q5_waddr;
            tb_wdata <= h4(q5_in[15:0], q5_in[31:16], q5_in[47:32], q5_in[63:48]);
        end
        if (q5_hj) begin hj_req <= 1'b1; hj_req_kind <= q5_hj_kind; hj_req_head <= q5_hj_head; end
        if (q5_xb) begin xb_we[q5_xb_u] <= 1'b1; xb_waddr <= q5_xb_a; xb_be <= q5_xb_be; xb_wdata <= {8{q5_sb}}; end
    end
    reg        q5_tb, q5_hj, q5_xb;
    reg [2:0]  q5_xb_u;
    reg [7:0]  q5_xb_a, q5_xb_be;
    reg [7:0]  q5_waddr;
    reg [63:0] q5_in;
    reg [1:0]  q5_hj_kind;
    reg [2:0]  q5_hj_head;
    wire pp_busy = pp_run || q1_v || q1b_v || q1c_v || q2_v || q2c_v || q3_v || q4_v || q5_tb || q5_hj || q5_xb || sqa_v || sq_v;

    function automatic [63:0] h4(input signed [15:0] a, input signed [15:0] b, input signed [15:0] c, input signed [15:0] d);
        reg signed [15:0] t0, t1, t2, t3;
        begin
            t0 = a + b + c + d; t1 = a - b + c - d; t2 = a + b - c - d; t3 = a - b - c + d;
            h4 = {t3, t2, t1, t0};
        end
    endfunction

    // ------------------------------------------------------------------
    // HJ: a head's job, user by user. Keys and queries: the H12 half of the
    // Hadamard rotation and the per-channel gain; keys and values: the
    // per-head scale and the 4-bit packing, into KVW.
    // ------------------------------------------------------------------
    localparam HJ_IDLE = 3'd0, HJ_LOAD = 3'd1, HJ_SUM = 3'd2, HJ_QUANT = 3'd3, HJ_NEXT = 3'd4, HJ_SCALE = 3'd5,
               HJ_QW = 3'd6;              // a cycle for hj_rcp to follow hj_m
    reg [2:0]  hj_state;
    reg [1:0]  hj_kind;                  // 0 k, 1 v, 2 q
    reg [2:0]  hj_head;
    reg [2:0]  hj_u;
    reg [5:0]  hj_i;                     // channel 0..47
    reg [3:0]  hj_a;
    reg [63:0] tr [0:11];                // the user's 12 groups
    reg [15:0] hj_amax;
    reg [31:0] hj_pack;                  // 8 nibbles
    reg [4:0]  hj_m;                     // the scale: m in 16..31
    reg signed [5:0] hj_e;               // ... and e in -4..11
    reg        hj_quant_done;            // keys: SUM is done, QUANT next
    reg        sc_busy;                  // SCALE: A = amax * 32/15 normalised to m * 2^e
    reg        sc_ld;                    // SCALE's first cycle: its input registered
    reg [15:0] sc_a;
    reg        s3_kv;
    reg [15:0] s3_kabs;
    reg [16:0] sc_x;
    reg signed [5:0] sc_e;
    reg        sc_ph, sc_fz, sc_f64, sc_f32, sc_f16;   // SCALE's step: compares (0) or step (1), and the compares
    reg        s1_sum_mode, s2_sum_mode;
    // pipeline of SUM and QUANT: s1 (sum / read), s2 (product), s3 (shift, store)
    reg        s1_v, s2_v, s3_v;
    reg [5:0]  s1_i, s2_i, s3_i;
    reg signed [17:0] s1_sum;            // clipped to 18 bits
    // the H12 sum, in three stages: s0 (two tree levels), s0b (two more), s1 (clip, column 0's sign)
    reg        s0_v, s0b_v;
    reg [5:0]  s0_i, s0b_i;
    reg signed [17:0] s0_q [0:2];
    reg        s0_sub3, s0_sub4, s0_neg, s0b_neg;
    reg signed [19:0] s0b_n;
    wire signed [35:0] s2_prod = mp2;
    reg        s1r_v, s1r_mode;
    reg [5:0]  s1r_i, s1s_i;
    reg        s1s_v, s1s_mode;
    reg signed [17:0] s1r_a, s1r_b;
    wire hj_buf = hj_head[0];
    wire [8:0] hj_c = hj_head * 48 + hj_i;
    reg  [8:0] hj_cs;                            // the gain's channel (s0c's), read as column 0's sign is applied
    always @(posedge clk) hj_cs <= hj_head * 48 + s0b_i;
    // H12 over the 12 groups' value b (tr rotates: [15:0] is it): a tree whose nodes add or
    // subtract by the row's signs, relative to the sign of the subtree's first group. The
    // sum is then relative to column 0, whose sign is applied last (after the clip, which is
    // symmetric).
    // the item's H12 row signs: a register loaded a cycle ahead from HJ_SUM's plain count (as a
    // function of hj_i, yosys put the table behind hj_i's own next-state logic: 12 ns)
    reg  [11:0] hj_sg;
    always @(posedge clk)
        hj_sg <= (hj_state == HJ_SUM && hj_i != 47) ? h12_row(hj_i[5:2] + {3'd0, hj_i[1:0] == 2'd3}) : h12_row(4'd0);
    wire signed [16:0] h1 [0:5];
    wire signed [17:0] h2 [0:2];
    wire signed [18:0] h3;
    wire signed [19:0] h4n;
    genvar ga;
    for (ga = 0; ga < 6; ga = ga + 1) begin : hl1
        llm_addsub #(17) u (.a({tr[2 * ga][15], tr[2 * ga][15:0]}), .b({tr[2 * ga + 1][15], tr[2 * ga + 1][15:0]}),
                            .sub(hj_sg[2 * ga] != hj_sg[2 * ga + 1]), .y(h1[ga]));
    end
    for (ga = 0; ga < 3; ga = ga + 1) begin : hl2
        llm_addsub #(18) u (.a({h1[2 * ga][16], h1[2 * ga]}), .b({h1[2 * ga + 1][16], h1[2 * ga + 1]}),
                            .sub(hj_sg[4 * ga] != hj_sg[4 * ga + 2]), .y(h2[ga]));
    end
    llm_addsub #(19) hl3 (.a({s0_q[0][17], s0_q[0]}), .b({s0_q[1][17], s0_q[1]}), .sub(s0_sub3), .y(h3));
    llm_addsub #(20) hl4 (.a({h3[18], h3}), .b({{2{s0_q[2][17]}}, s0_q[2]}), .sub(s0_sub4), .y(h4n));
    wire signed [47:0] hj_h12c = clip_sym(s0b_n, 17);
    wire signed [17:0] hj_h12s;
    reg        s0c_v, s0c_neg;
    reg [5:0]  s0c_i;
    reg signed [17:0] s0c_c;
    llm_addsub #(18) hneg (.a(18'sd0), .b(s0c_c), .sub(s0c_neg), .y(hj_h12s));
    // the scale's end: m and e from x (32..63 after right shifts, or 16..31)
    wire [6:0]  sc_mr = ({1'b0, sc_x[5:0]} + 7'd1) >> 1;         // x in 32..63: rounded to 16..32
    wire signed [5:0] sc_er = sc_e + 6'sd1;
    // shifts and clips of the s2 products
    wire signed [16:0] hj_kq = ((s2_prod >>> (SK - 1)) + 36'sd1) >>> 1;               // keys: 16 bits (|.| <= 2^14)
    wire signed [15:0] hj_qq = ((s2_prod >>> (SQ - 1)) + 36'sd1) >>> 1;               // queries, then to 8 bits
    wire signed [47:0] hj_q8c = clip_sym(hj_qq, 7);
    wire signed [7:0]  hj_q8 = hj_q8c[7:0];
    // quant: rshift by 12 + e (8..23) to 4 bits
    wire signed [28:0] hj_p29 = s2_prod[28:0];                    // khb or vhb (16) times the reciprocal (13)
    wire signed [28:0] hj_t = (hj_p29 >>> 7) >>> (hj_e + 6'sd4);
    reg  signed [21:0] s3_t;                                      // quant: shifted, rounded next
    reg        s3_q, s4_q;
    reg [5:0]  s3_qi, s4_qi;
    reg [3:0]  s4_n;
    wire signed [21:0] hj_r = (s3_t + 22'sd1) >>> 1;
    wire signed [47:0] hj_nc = sat_tc(hj_r, 3);
    wire [3:0]  hj_n = hj_nc[3:0];
    wire [15:0] hj_kabs = (hj_kq < 0) ? -hj_kq[15:0] : hj_kq[15:0];
    wire [15:0] hj_sa = (hj_kind == 2'd0) ? hj_amax : amax_v[{hj_buf, hj_u}];     // SCALE's largest magnitude
    always @(*) begin
        tb_raddr  = {hj_buf, 7'd0} + hj_u * 12 + hj_a;
        ckq_raddr = (nu_state != 3'd0) ? {1'b1, 1'b0, nu_w, nu_q[1]} : (eu_busy || e1_v) ? {1'b1, 1'b0, eu_i[8:2]} : {1'b0, hj_cs[8:1]};
        khb_raddr = hj_i;
        vhb_raddr = {hj_buf, 9'd0} + hj_u * 48 + hj_i;
    end
    // the scale's reciprocal, from a copy of hj_m: two cycles after hj_m (HJ_QW and QUANT's first
    // give them; as a table of hj_m itself, yosys put it behind SCALE's logic)
    reg [3:0]  hj_m_d;
    reg [12:0] hj_rcp;
    always @(posedge clk) begin hj_m_d <= hj_m[3:0]; hj_rcp <= recip_tab(hj_m_d); end
    // HJ_NEXT: the pipeline has drained (a cycle late, and only once HJ_NEXT has lasted a cycle)
    reg hj_drained;
    always @(posedge clk)
        hj_drained <= hj_state == HJ_NEXT && !(s0_v || s0b_v || s0c_v || s1_v || s1r_v || s1s_v || s2_v || s3_v || s3_q || s4_q || s3_kv || qb_we0 || qb_we);
    // the scale byte's place and value, and the packed keys' or values' row, from the job's registers
    reg [9:0]  kvw_sc_addr, kvw_nb_base;
    reg [3:0]  kvw_sc_be;
    reg [31:0] kvw_sc_data;
    wire [3:0] hj_slot = (hj_kind == 2'd1 ? 4'd6 : 4'd0) + hj_head;
    always @(posedge clk) begin
        kvw_sc_addr <= hj_u * 128 + 10'd72 + hj_slot / 4;
        kvw_sc_be   <= 4'd1 << (hj_slot % 4);
        kvw_sc_data <= {4{hj_m[3:0], hj_e[3:0] + 4'd4}};
        kvw_nb_base <= hj_u * 128 + (hj_kind == 2'd1 ? 10'd36 : 10'd0) + hj_head * 6;
    end
    always @(posedge clk) begin
        kvw_we <= 1'b0; qb_we0 <= 1'b0; khb_we <= 1'b0;
        // s3 -> s4: the query's byte, rounded and clipped, into QB
        qb_we <= qb_we0; qb_waddr <= qb_waddr0; qb_byte <= qb_byte0; qb_wval <= qb_wc[7:0];
        s1_v <= 1'b0; s0_v <= 1'b0;
        begin
            if (hj_req && hj_state != HJ_IDLE) $display("llm_engine: a head job came while one was running");
            case (hj_state)
                HJ_IDLE: if (hj_req) begin
                    hj_kind <= hj_req_kind; hj_head <= hj_req_head; hj_u <= 0;
                    hj_state <= (hj_req_kind == 2'd1) ? HJ_SCALE : HJ_LOAD;   // (hj_a is 0: LOAD left it so)
                end
                HJ_LOAD: begin
                    // tb_q is the group read last cycle
                    if (hj_a != 0) tr[hj_a - 1] <= tb_q;
                    if (hj_a == 12) begin hj_a <= 0; hj_i <= 0; hj_amax <= 0; hj_state <= HJ_SUM; end
                    else hj_a <= hj_a + 4'd1;
                end
                HJ_SUM: begin
                    s0_v <= 1'b1; s0_i <= hj_i;
                    for (int m = 0; m < 3; m = m + 1) s0_q[m] <= h2[m];
                    s0_sub3 <= hj_sg[0] != hj_sg[4]; s0_sub4 <= hj_sg[0] != hj_sg[8]; s0_neg <= !hj_sg[0];
                    for (int a = 0; a < 12; a = a + 1) tr[a] <= {tr[a][15:0], tr[a][63:16]};
                    if (hj_i == 47) hj_state <= HJ_NEXT; else hj_i <= hj_i + 6'd1;
                end
                HJ_SCALE: begin
                    // A = amax * 4369 >> 11; e = bitlen(A) - 5, m = rshift(A, e); m = 32 -> 16, e + 1
                    if (!sc_busy && !sc_ld) begin sc_a <= hj_sa; sc_ld <= 1'b1; end
                    else if (!sc_busy) begin
                        // amax * 4369 >> 11, as two levels of adds (4369 = 4096 + 256 + 16 + 1)
                        sc_x <= ((({13'd0, sc_a} << 12) + ({13'd0, sc_a} << 8)) + (({13'd0, sc_a} << 4) + {13'd0, sc_a})) >> 11;
                        sc_e <= 0; sc_busy <= 1'b1; sc_ld <= 1'b0; sc_ph <= 1'b0;
                    end else if (!sc_ph) begin
                        // each step in two cycles: sc_x's compares into flags, then the step on them
                        sc_fz <= sc_x == 0; sc_f64 <= sc_x >= 64; sc_f32 <= sc_x >= 32; sc_f16 <= sc_x >= 16; sc_ph <= 1'b1;
                    end else begin
                        sc_ph <= 1'b0;
                        if (sc_fz) begin
                            hj_m <= 5'd16; hj_e <= -6'sd4; sc_busy <= 1'b0; hj_state <= HJ_QW;
                        end else if (sc_f64) begin
                            sc_x <= sc_x >> 1; sc_e <= sc_e + 6'sd1;
                        end else if (sc_f32) begin
                            hj_m <= (sc_mr == 32) ? 5'd16 : sc_mr[4:0];
                            hj_e <= (sc_mr == 32) ? ((sc_er + 6'sd1 > 11) ? 6'sd11 : sc_er + 6'sd1) : ((sc_er > 11) ? 6'sd11 : sc_er);
                            sc_busy <= 1'b0; hj_state <= HJ_QW;
                        end else if (sc_f16) begin
                            hj_m <= sc_x[4:0]; hj_e <= (sc_e < -4) ? -6'sd4 : sc_e;
                            sc_busy <= 1'b0; hj_state <= HJ_QW;
                        end else begin
                            sc_x <= sc_x << 1; sc_e <= sc_e - 6'sd1;
                        end
                    end
                end
                HJ_QW: begin hj_i <= 0; hj_state <= HJ_QUANT; end
                HJ_QUANT: begin
                    s1_v <= 1'b1; s1_i <= hj_i; s1_sum_mode <= 1'b0;
                    if (hj_i == 47) hj_state <= HJ_NEXT; else hj_i <= hj_i + 6'd1;
                end
                HJ_NEXT: if (hj_drained) begin
                    // this user is done (keys: SUM then QUANT)
                    if (hj_kind == 2'd0 && !hj_quant_done) begin
                        hj_quant_done <= 1'b1; hj_state <= HJ_SCALE;
                    end else begin
                        hj_quant_done <= 1'b0;
                        if (hj_kind != 2'd2) begin
                            // the scale byte: slot (v ? 6 : 0) + head, at word 72 + slot/4, byte slot%4
                            kvw_we <= 1'b1; kvw_waddr <= kvw_sc_addr; kvw_be <= kvw_sc_be; kvw_wdata <= kvw_sc_data;
                        end
                        if (hj_u == U - 1) hj_state <= HJ_IDLE;
                        else begin
                            hj_u <= hj_u + 3'd1;
                            hj_state <= (hj_kind == 2'd1) ? HJ_SCALE : HJ_LOAD;
                        end
                    end
                end
                default: hj_state <= HJ_IDLE;
            endcase
            // s0 -> s0b -> s1: the rest of the H12 tree, the clip and column 0's sign
            s0b_v <= s0_v; s0b_i <= s0_i; s0b_n <= h4n; s0b_neg <= s0_neg;
            // s0b -> s0c: the clip; s0c -> s1: column 0's sign
            s0c_v <= s0b_v; s0c_i <= s0b_i; s0c_c <= hj_h12c[17:0]; s0c_neg <= s0b_neg;
            if (s0c_v) begin s1_v <= 1'b1; s1_i <= s0c_i; s1_sum_mode <= 1'b1; s1_sum <= hj_h12s; end
            // s1 -> s1r: the product's operands (gain, or the scale's reciprocal)
            s1r_v <= s1_v; s1r_i <= s1_i; s1r_mode <= s1_sum_mode;
            if (s1_sum_mode) begin
                s1r_a <= s1_sum;
                s1r_b <= $signed({2'b0, s1_i[0] ? (hj_kind == 2'd0 ? cka_q[31:16] : ckb_q[31:16])
                                                : (hj_kind == 2'd0 ? cka_q[15:0] : ckb_q[15:0])});
            end else begin
                s1r_a <= $signed(hj_kind == 2'd0 ? khb_q : vhb_q);
                s1r_b <= $signed({5'b0, hj_rcp});
            end
            // s1r -> s1s: the product (S2), whose operands went in at s1r
            s1s_v <= s1r_v; s1s_i <= s1r_i; s1s_mode <= s1r_mode;
            // s1s -> s2
            s2_v <= s1s_v; s2_i <= s1s_i;
            s2_sum_mode <= s1s_mode;
            // s2 -> s3: shift and store
            s3_v <= s2_v;
            if (s2_v) begin
                if (s2_sum_mode) begin
                    if (hj_kind == 2'd0) begin
                        khb_we <= 1'b1; khb_waddr <= s2_i; khb_wdata <= hj_kq[15:0];

                    end else begin
                        qb_we0 <= 1'b1; qb_waddr0 <= hj_u * 36 + hj_head * 6 + s2_i[5:3];
                        qb_byte0 <= s2_i[2:0]; qb_wsh <= s2_prod >>> (SQ - 1);
                    end
                end
            end
            s3_q <= s2_v && !s2_sum_mode; s3_qi <= s2_i; s3_t <= hj_t[21:0];
            // the keys' largest magnitude, a stage after the key (HJ_NEXT waits for s3_v)
            s3_kv <= s2_v && s2_sum_mode && hj_kind == 2'd0; s3_kabs <= hj_kabs;
            if (s3_kv && s3_kabs > hj_amax) hj_amax <= s3_kabs;
            // s3 -> s4: the nibble, rounded and clipped; at s4, packed 8 to a word
            s4_q <= s3_q; s4_qi <= s3_qi; s4_n <= hj_n;
            if (s4_q) begin
                for (int k = 0; k < 8; k = k + 1) if (s4_qi[2:0] == k) hj_pack[4 * k +: 4] <= s4_n;
                if (s4_qi[2:0] == 3'd7) begin
                    kvw_we <= 1'b1; kvw_be <= 4'b1111;
                    kvw_waddr <= kvw_nb_base + s4_qi[5:3];
                    kvw_wdata <= {s4_n, hj_pack[27:0]};
                end
            end
        end
        if (reset) begin
            hj_state <= HJ_IDLE; s0c_v <= 1'b0; s1r_v <= 1'b0; s1s_v <= 1'b0; s2_v <= 1'b0; s3_v <= 1'b0; s0b_v <= 1'b0; s3_q <= 1'b0; s4_q <= 1'b0; hj_quant_done <= 1'b0; sc_busy <= 1'b0;
            sc_ld <= 1'b0; s3_kv <= 1'b0; hj_a <= 0;
        end      // (last: only what it names is reset)
    end
    wire hj_busy = (hj_state != HJ_IDLE) || hj_req;

    // ------------------------------------------------------------------
    // NU: RMSNorm. Per user: 1/sqrt(sum of squares) from a table; then each
    // value x -> clip((x * G >> 16) * r >> (s2 + e)), 2 lanes a cycle, into XB.
    // ------------------------------------------------------------------
    reg        nu_go;
    reg [7:0]  nu_s2;
    reg [2:0]  nu_u;
    reg [5:0]  nu_w;
    reg [1:0]  nu_q;                     // quarter of the entry: lanes 2q, 2q+1
    (* fsm_encoding = "one-hot" *)       // (yosys keeps it binary otherwise)
    reg [2:0]  nu_state;                 // 0 idle, 1 load, 4 scale, 2 table, 3 run
    reg        nu_wl, nu_ul;             // nu_w == 35, nu_u == U - 1: registered (nu_w steps every 4th cycle)
    reg [43:0] nu_x;
    reg [5:0]  nu_e;
    reg [16:0] nu_r;
    reg [16:0] rsqrt_q;
    reg [7:0]  nu_m;
    reg        n1_v, n2_v, n3_v, n4_v;
    reg [1:0]  n1_q, n2_q, n3_q, n4_q, n3b_q;
    reg        n3b_v;
    reg [2:0]  n3b_u;
    reg [5:0]  n3b_w, n3b_e;
    reg [2:0]  n1_u, n2_u, n3_u, n4_u;
    reg [5:0]  n1_w, n2_w, n3_w, n4_w;
    reg [5:0]  n2_e, n3_e, n4_e;
    reg [4:0]  n4_sv;                    // n4's shift, s2 - 10 + e, worked out at n3
    reg [16:0] n2_r, n3_r;
    wire signed [34:0] n2_p0 = mp0_r[34:0], n2_p1 = mp1_r[34:0];
    reg signed [17:0] n3_t [0:1];
    wire signed [35:0] n4_p0 = mp2, n4_p1 = mp3;
    always @(posedge clk) rsqrt_q <= rsqrt_rom[nu_m];
    // lane 0's multiplier, which the embedding also uses (the two never run together)
    wire [31:0] nu_g = n1_q[0] ? ckb_q : cka_q;                  // lanes 2q, 2q+1's gains
    reg signed [17:0] nu_x0, nu_x1;
    always @(*) begin
        nu_x0 = res_q[17:0]; nu_x1 = res_q[35:18];
        for (int k = 1; k < 4; k = k + 1) if (n1_q == k) begin nu_x0 = res_q[36 * k +: 18]; nu_x1 = res_q[36 * k + 18 +: 18]; end
    end
    reg        n1b_v, n1c_v;
    reg [1:0]  n1c_q;
    reg [2:0]  n1c_u;
    reg [5:0]  n1c_w, n1c_e;
    reg [16:0] n1c_r;
    reg [1:0]  n1b_q;
    reg [2:0]  n1b_u;
    reg [5:0]  n1b_w, n1b_e;
    reg [16:0] n1b_r;
    reg signed [17:0] n1b_x0, n1b_x1;
    reg [15:0] n1b_g0, n1b_g1;
    reg        nu_hi;
    reg [43:0] nu_ss;
    always @(posedge clk) begin
        n1_v <= 1'b0;
        begin
            case (nu_state)
                3'd0: if (nu_go) begin nu_u <= 0; nu_w <= 0; nu_q <= 0; res_nu_a <= 0; nu_state <= 3'd1; end
                3'd1: begin nu_ss <= ss_rd; nu_state <= 3'd5; end
                3'd5: begin nu_x <= (nu_ss == 0) ? 44'd1 : nu_ss; nu_hi <= |nu_ss[43:8]; nu_e <= 0; nu_state <= 3'd4; end
                3'd4: begin
                    // e: the even shift that leaves 7 or 8 bits of the sum of squares
                    if (nu_hi) begin nu_x <= nu_x >> 2; nu_hi <= |nu_x[43:10]; nu_e <= nu_e + 6'd1; end   // nu_hi = |nu_x[43:8]
                    else begin nu_m <= nu_x[7:0]; nu_state <= 3'd2; end
                end
                3'd2: nu_state <= 3'd3;          // the table is read
                3'd3: begin
                    if (nu_w == 0 && nu_q == 0) nu_r <= rsqrt_q;
                    n1_v <= 1'b1; n1_u <= nu_u; n1_w <= nu_w; n1_q <= nu_q;
                    nu_q <= nu_q + 2'd1;
                    if (nu_q == 2'd3) res_nu_a <= res_nu_a + 9'd1;     // = nu_u * 36 + nu_w for the next word
                    if (nu_q == 2'd3) begin
                        if (nu_wl) begin
                            nu_w <= 0;
                            if (nu_ul) nu_state <= 3'd0;
                            else begin nu_u <= nu_u + 3'd1; nu_state <= 3'd1; end
                        end else nu_w <= nu_w + 6'd1;
                    end
                end
                default: nu_state <= 3'd0;
            endcase
            nu_wl <= (nu_w == 6'd35); nu_ul <= (nu_u == U - 1);
            // n1 (RES and the gains were read last cycle) -> n1b: the lanes' operands
            n1b_v <= n1_v; n1b_u <= n1_u; n1b_w <= n1_w; n1b_q <= n1_q; n1b_e <= nu_e;
            n1b_r <= (n1_w == 0 && n1_q == 0) ? rsqrt_q : nu_r;
            n1b_x0 <= nu_x0; n1b_x1 <= nu_x1; n1b_g0 <= nu_g[15:0]; n1b_g1 <= nu_g[31:16];
            // n1b -> n1c: x * G (S0, S1), whose operands went in at n1b
            n1c_v <= n1b_v; n1c_u <= n1b_u; n1c_w <= n1b_w; n1c_q <= n1b_q; n1c_e <= n1b_e; n1c_r <= n1b_r;
            // n1c -> n2
            n2_v <= n1c_v; n2_u <= n1c_u; n2_w <= n1c_w; n2_q <= n1c_q; n2_e <= n1c_e; n2_r <= n1c_r;
            // n2 -> n3: >> 16
            n3_v <= n2_v; n3_u <= n2_u; n3_w <= n2_w; n3_q <= n2_q; n3_e <= n2_e;
            n3_t[0] <= ((n2_p0 >>> 15) + 35'sd1) >>> 1; n3_t[1] <= ((n2_p1 >>> 15) + 35'sd1) >>> 1;
            n3_r <= n2_r;
            // n3 -> n3b: * r (S2, S3), whose operands went in at n3
            n3b_v <= n3_v; n3b_u <= n3_u; n3b_w <= n3_w; n3b_q <= n3_q; n3b_e <= n3_e;
            // n3b -> n4
            n4_v <= n3b_v; n4_u <= n3b_u; n4_w <= n3b_w; n4_q <= n3b_q; n4_e <= n3b_e;
            n4_sv <= nu_s2[4:0] - 5'd10 + n3b_e[4:0];
        end
        if (reset) begin
            nu_state <= 3'd0; n1b_v <= 1'b0; n1c_v <= 1'b0; n2_v <= 1'b0; n3_v <= 1'b0; n3b_v <= 1'b0; n4_v <= 1'b0;
        end      // (last: only what it names is reset)
    end
    // n4 -> n5: >> (s2 + e) - 1, s2 in 10..13 (llm_int), e in 0..18; n5 -> XB: rounded, clipped to
    // 8 bits; a quarter entry a cycle
    wire [4:0]  nu_sv = n4_sv;
    reg  [15:0] nu_out;
    reg         n6_v;
    reg  [1:0]  n6_q;
    reg  [2:0]  n6_u;
    reg  [5:0]  n6_w;
    reg  [15:0] n6_out;
    reg signed [26:0] nu_p9 [0:1], nu_t [0:1], nu_rr [0:1];
    reg signed [26:0] n5_t [0:1], n4s_t [0:1];
    reg        n4s_v;
    reg [1:0]  n4s_q;
    reg [2:0]  n4s_u;
    reg [5:0]  n4s_w;
    reg        n5_v;
    reg [1:0]  n5_q;
    reg [2:0]  n5_u;
    reg [5:0]  n5_w;
    reg signed [47:0] nu_c [0:1];
    always @(*) for (int j = 0; j < 2; j = j + 1) begin
        nu_p9[j] = (j == 0 ? n4_p0 : n4_p1) >>> 9;                                   // |n4_p| < 2^35
        nu_t[j]  = nu_p9[j] >>> nu_sv;
        nu_rr[j] = n5_t[j];
        nu_c[j]  = clip_sym(nu_rr[j], 7);
        nu_out[8 * j +: 8] = nu_c[j][7:0];
    end
    always @(posedge clk) begin
        n4s_v <= n4_v && !reset; n4s_q <= n4_q; n4s_u <= n4_u; n4s_w <= n4_w;
        for (int j = 0; j < 2; j = j + 1) n4s_t[j] <= nu_t[j];
        n5_v <= n4s_v && !reset; n5_q <= n4s_q; n5_u <= n4s_u; n5_w <= n4s_w;
        for (int j = 0; j < 2; j = j + 1) n5_t[j] <= (n4s_t[j] + 27'sd1) >>> 1;
        n6_v <= n5_v && !reset; n6_q <= n5_q; n6_u <= n5_u; n6_w <= n5_w; n6_out <= nu_out;
    end
    wire nu_busy = (nu_state != 3'd0) || n1_v || n1b_v || n1c_v || n2_v || n3_v || n3b_v || n4_v || n4s_v || n5_v || n6_v;
    wire nu_write = n6_v;

    // ------------------------------------------------------------------
    // EU: an input word's row (in EBUF) to the residual, one value a cycle:
    // x = clip((q * M) * Ge >> she), she in 15..22 (llm_int)
    // ------------------------------------------------------------------
    reg        eu_go, eu_busy, eu_int8;
    reg [7:0]  eu_she;
    reg [2:0]  eu_sh3;                   // she - 15 (mod 8): the shift past the first 14
    reg [2:0]  eu_u;
    reg [8:0]  eu_i;
    reg        e1_v, e1a_v, e1b_v, e2_v, e2b_v, e3_v, e4_v;
    reg signed [8:0] e1a_q;
    reg [15:0] e1a_g;
    reg [8:0]  e2b_i;
    reg [8:0]  e1a_i, e1b_i;
    reg signed [15:0] e1b_g;
    reg [8:0]  e1_i, e2_i, e3_i, e4_i;
    wire signed [16:0] e2_p;             // q * M, the multiplier's output register
    reg signed [15:0] e2_g;
    wire signed [32:0] e3_p = mp1_r[32:0];
    reg signed [17:0] e4_x;
    always @(*) begin
        ebuf_raddr = eu_int8 ? eu_i[8:2] : {1'b0, eu_i[8:3]};
    end
    reg [7:0] e1_byte;
    reg [3:0] e1_nib;
    always @(*) begin
        e1_byte = ebuf_q[8 * e1_i[1:0] +: 8];
        e1_nib  = ebuf_q[4 * e1_i[2:0] +: 4];
    end
    wire signed [8:0] eu_q = eu_int8 ? {e1_byte[7], e1_byte} : {{5{e1_nib[3]}}, e1_nib};
    // e1 -> e2: q * M, with the operands in A and B (e1b) and the product in the output register (e2)
    wire signed [17:0] e2_pf;
`ifdef SYNTH
    MULT9X9 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
              .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_e2 (
        .A(e1a_q), .B({1'b0, eu_M}), .SIA(9'd0), .SIB(9'd0), .ASIGN(1'b1), .BSIGN(1'b1), .ASEL(1'b0), .BSEL(1'b0),
        .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(e2_pf), .SOA(), .SOB());
`else
    reg signed [8:0]  e1b_q, e1b_m;
    reg signed [17:0] e2_pq;
    always @(posedge clk) begin e1b_q <= e1a_q; e1b_m <= $signed({1'b0, eu_M}); e2_pq <= e1b_q * e1b_m; end
    assign e2_pf = e2_pq;
`endif
    assign e2_p = e2_pf[16:0];
    wire signed [18:0] eu_t = (e3_p >>> 14) >>> eu_sh3;                         // she - 15 = she[2:0] - 7 (mod 8)
    wire signed [18:0] eu_r = (eu_t + 19'sd1) >>> 1;
    reg        e3b_v, e3s_v;
    reg [8:0]  e3s_i;
    reg signed [18:0] e3s_t;
    reg [8:0]  e3b_i;
    reg signed [18:0] e3b_r;
    wire signed [47:0] eu_rc = clip_sym(e3b_r, 17);
    always @(posedge clk) begin
        e1_v <= 1'b0;
        begin
            if (eu_go) begin eu_busy <= 1'b1; eu_i <= 0; end
            else if (eu_busy && eu_i != 288) begin
                e1_v <= 1'b1; e1_i <= eu_i; eu_i <= eu_i + 9'd1;
            end
            // e1: EBUF and the gains were read -> e1a: the value (from EBUF's word) and its gain
            e1a_v <= e1_v; e1a_i <= e1_i; e1a_q <= eu_q; e1a_g <= g_q[16 * e1_i[1:0] +: 16];
            // e1a -> e1b: the value in the multiplier's A register
            e1b_v <= e1a_v; e1b_i <= e1a_i; e1b_g <= e1a_g;
            // e1b -> e2: q * M
            e2_v <= e1b_v; e2_i <= e1b_i;
            e2_g <= e1b_g;
            // e2 -> e2b: * Ge (S1), whose operands went in at e2
            e2b_v <= e2_v; e2b_i <= e2_i;
            // e2b -> e3
            e3_v <= e2b_v; e3_i <= e2b_i;
            // e3 -> e4: >> she, clipped
            e3s_v <= e3_v; e3s_i <= e3_i; e3s_t <= eu_t;
            // e3s -> e3b: rounded
            e3b_v <= e3s_v; e3b_i <= e3s_i; e3b_r <= (e3s_t + 19'sd1) >>> 1;
            // e3b -> e4: clipped
            e4_v <= e3b_v; e4_i <= e3b_i;
            e4_x <= eu_rc[17:0];
            if (e4_v && e4_i == 287) eu_busy <= 1'b0;
        end
        if (reset) begin
            eu_busy <= 1'b0; e1a_v <= 1'b0; e1b_v <= 1'b0; e2_v <= 1'b0; e2b_v <= 1'b0; e3_v <= 1'b0; e3s_v <= 1'b0; e3b_v <= 1'b0; e4_v <= 1'b0;
        end      // (last: only what it names is reset)
    end

    // ------------------------------------------------------------------
    // AU: attention for one user. Scores come from the DP (keys pass); a
    // softmax pass turns them into value weights; the DP sums the values
    // (into SCB); a last pass scales the sums into XB.
    // ------------------------------------------------------------------
    reg signed [27:0] au_max [0:H-1];
    reg signed [27:0] sc_hold [0:H-1];
    reg [23:0] tot [0:H-1];
    // scores, as the keys pass gives them: sc = raw * m >> (EK - e); EK in 5..9 (llm_int), so the
    // shift is -6..13, and |sc| < 2^27
    // a0: the row's sum, copied in the cycle it holds (the next row's first word lands a cycle on);
    // res_h, res_t and res_ks are held until the next row ends, 6 or more cycles on
    reg               a0_v;
    reg signed [17:0] a0_raw;
    always @(posedge clk) begin a0_v <= res_v && dp_kind == K_SC && !reset; a0_raw <= acc[0][17:0]; end
    wire signed [17:0] au_raw = a0_raw;                       // |q.k| <= 48 * 127 * 8
    wire [3:0] au_m4 = res_ks[7:4];      // m = 16 + m4: raw * m as shifts and adds, no DSP
    wire signed [23:0] au_raw_m = (au_raw <<< 4) + (au_m4[0] ? au_raw : 18'sd0) + (au_m4[1] ? (au_raw <<< 1) : 19'sd0)
                                + (au_m4[2] ? (au_raw <<< 2) : 20'sd0) + (au_m4[3] ? (au_raw <<< 3) : 21'sd0);
    wire signed [7:0]  au_ksh = EK - ($signed({4'b0, res_ks[3:0]}) - 8'sd4);
    // three stages: a1 the mantissa's product, a2 the shift, a3 the largest and the store
    reg        a1_v, a2_v;
    reg [2:0]  a1_h, a2_h;
    reg [7:0]  a1_t, a2_t;
    reg signed [23:0] a1_rawm;
    reg signed [7:0]  a1_ksh;
    reg signed [27:0] a2_sc;
    // the shift's amounts and side worked out at a1; a1 -> a1s the shift, a1s -> a2 the rounding
    reg        a1_pos;
    reg [3:0]  a1_shr;
    reg [2:0]  a1_shl;
    reg        a1s_v, a1s_pos;
    reg [2:0]  a1s_h;
    reg [7:0]  a1s_t;
    reg signed [27:0] a1s_rt, a1s_lt, a1s_max;
    wire signed [27:0] au_sc = a1s_pos ? ((a1s_rt + 28'sd1) >>> 1) : a1s_lt;
    reg signed [27:0] a2_max;                                       // the head's largest so far
    reg signed [27:0] a1_max;
    always @(*) begin
        a1_max = au_max[0];
        for (int k = 1; k < 6; k = k + 1) if (a1_h == k) a1_max = au_max[k];
    end
    reg        au_we;
    reg [7:0]  au_wa;
    reg [215:0] au_wd;
    always @(posedge clk) begin
        au_we <= 1'b0;
        a1_v <= a0_v && !reset; a1s_v <= a1_v && !reset; a2_v <= a1s_v && !reset;
        a1_h <= res_h; a1_t <= res_t; a1_rawm <= au_raw_m; a1_ksh <= au_ksh;
        a1_pos <= (au_ksh > 0); a1_shr <= au_ksh[3:0] - 4'd1; a1_shl <= -au_ksh[2:0];
        a1s_h <= a1_h; a1s_t <= a1_t; a1s_pos <= a1_pos; a1s_max <= a1_max;  // a head's last update was 36+ cycles ago
        a1s_rt <= a1_rawm >>> a1_shr;
        a1s_lt <= $signed({{4{a1_rawm[23]}}, a1_rawm}) <<< a1_shl;
        a2_h <= a1s_h; a2_t <= a1s_t; a2_sc <= au_sc; a2_max <= a1s_max;
        // a2 -> a3: the head's largest so far, a stage after its compare (the head's next
        // score comes 36 or more cycles later)
        a3_v <= a2_v && !reset; a3_h <= a2_h; a3_sc <= a2_sc; a3_up <= (a2_t == 0 || a2_sc > a2_max);
        if (a3_v && a3_up) for (int k = 0; k < 6; k = k + 1) if (a3_h == k) au_max[k] <= a3_sc;
        if (a2_v) begin
            for (int k = 0; k < 6; k = k + 1) if (a2_h == k) sc_hold[k] <= a2_sc;
            if (a2_h == 3'd5) begin
                au_we <= 1'b1; au_wa <= a2_t;
                au_wd <= {a2_t[0] ? vs_buf1 : vs_buf0, a2_sc, sc_hold[4], sc_hold[3], sc_hold[2], sc_hold[1], sc_hold[0]};
            end
        end
    end
    reg        a3_v, a3_up;
    reg [2:0]  a3_h;
    reg signed [27:0] a3_sc;
    wire au_busy = a0_v || a1_v || a1s_v || a2_v || a3_v || au_we;
    // SCB's write port: the scores, or VACC in the values' pass
    always @(*) begin
        if (dp_kind == K_OUT) begin scb_we = d4_v; scb_waddr = {2'b0, d4_j}; scb_wdata = {24'd0, vacc_new}; end
        else begin scb_we = au_we; scb_waddr = au_wa; scb_wdata = au_wd; end
    end
    // the softmax pass: t = 0..pos, 3 cycles a position; lane i does head 3i + c in cycle c
    reg        sm_go, sm_busy, sm_more;
    reg [8:0]  sm_t;
    reg [1:0]  sm_c;
    reg        m1_v, m1b_v, m2_v, m2b_v, m3_v, m4_v, m4b_v, m5_v, m6_v;
    reg [7:0]  m2b_t;
    reg [1:0]  m2b_c;
    reg [7:0]  m2b_vs [0:1];
    reg [7:0]  m1_t, m1b_t, m2_t, m3_t, m4_t, m4b_t, m5_t, m6_t;
    reg [1:0]  m1_c, m1b_c, m2_c, m3_c, m4_c, m4b_c, m5_c, m6_c;
    reg signed [27:0] m1b_max [0:1], m1b_sc [0:1];     // m1: the lane's score as read, and the largest
    reg [7:0]  m1b_vs [0:1];
    reg [7:0]  m5_sh [0:1], m5_vs [0:1];
    reg        m7_v;
    reg [7:0]  m7_t;
    reg [1:0]  m7_c;
    reg signed [7:0] m6_s [0:1];         // its shift
    reg [16:0] m2_diff [0:1];
    reg [7:0]  m2_vs [0:1], m3_vs [0:1], m4_vs [0:1], m4b_vs [0:1];
    wire [32:0] m3_dp0 = mp0_r[32:0], m3_dp1 = mp1_r[32:0];
    reg [9:0]  m4_d [0:1];
    reg [9:0]  m4b_d [0:1];              // a copy of m4_d: share_of's table, a ROM of it, sits behind a plain register
    reg [7:0]  sm_w [0:H-1];             // the position's weights
    // the share: rshift(EXP2[d % 32], d / 32 + 3); 0 once the shift passes 11
    function automatic [7:0] share_of(input [9:0] d);
        reg [10:0] e;
        reg [10:0] t;
        begin
            e = exp2_tab(d[4:0]);
            t = e >> ({1'b0, d[9:5]} + 6'd2);
            share_of = (d[9:5] > 5'd8) ? 8'd0 : ((t + 11'd1) >> 1);
        end
    endfunction
    // the value weight: min(rshift(a * m, 5 + EV - e), 255); the shift is 9 + EV - vs[3:0] >= -3 (EV >= 3)
    // In two steps: the product a * (16 + vs[7:4]), then the shift 9 + EV - vs[3:0] (>= -3: EV >= 3)
    function automatic [12:0] vw_prod(input [7:0] a, input [7:0] vs);
        vw_prod = {a, 4'd0} + (vs[4] ? a : 8'd0) + (vs[5] ? {a, 1'b0} : 9'd0) + (vs[6] ? {a, 2'b0} : 10'd0)
                + (vs[7] ? {a, 3'b0} : 11'd0);                     // no DSP
    endfunction
    function automatic [7:0] vw_shift(input [12:0] p, input signed [7:0] s);
        reg [12:0] t;
        reg [20:0] l;
        reg [12:0] r;
        begin
            t = (s > 13) ? 13'd0 : (p >> (s[3:0] - 4'd1));
            l = {8'd0, p} << (-s[1:0]);
            r = (s > 0) ? ((s > 13) ? 13'd0 : ((t + 13'd1) >> 1)) : ((|l[20:8]) ? 13'd255 : l[12:0]);
            vw_shift = (|r[12:8]) ? 8'd255 : r[7:0];
        end
    endfunction
    // lane i's operands for head 3i + c
    reg signed [27:0] m1_max [0:1], m1_sc [0:1];
    reg [7:0]  m1_vs [0:1];
    reg [15:0] m2_kap [0:1];
    reg [7:0]  m4_sh [0:1], m7_w [0:1];
    reg [12:0] m7_r [0:1];
    reg        m7_wpos [0:1];
    reg [12:0] m7_wt [0:1];
    reg [20:0] m7_wl [0:1];
    reg        m8_v;
    reg [7:0]  m8_t;
    reg [1:0]  m8_c;
    always @(*) for (int i = 0; i < 2; i = i + 1) begin
        m1_max[i] = au_max[3 * i]; m1_sc[i] = scb_q[28 * (3 * i) +: 28]; m1_vs[i] = scb_q[168 + 8 * (3 * i) +: 8];
        m2_kap[i] = kap[3 * i];
        for (int c = 1; c < 3; c = c + 1) begin
            if (m1_c == c) begin
                m1_max[i] = au_max[3 * i + c]; m1_sc[i] = scb_q[28 * (3 * i + c) +: 28]; m1_vs[i] = scb_q[168 + 8 * (3 * i + c) +: 8];
            end
            if (m2_c == c) m2_kap[i] = kap[3 * i + c];
        end
        m4_sh[i] = share_of(m4b_d[i]);
        // m7's value weight: the shift's rounding and clip (vw_shift, in two stages)
        m7_r[i] = m7_wpos[i] ? ((m7_wt[i] + 13'd1) >> 1) : ((|m7_wl[i][20:8]) ? 13'd255 : m7_wl[i][12:0]);
        m7_w[i] = (|m7_r[i][12:8]) ? 8'd255 : m7_r[i][7:0];
    end
    // m6's share * m (16 + vs[7:4]): on the board in MULT9X9s whose A and B registers take the share
    // and m as m5 does and whose output register is m6's (both are loaded every cycle); in
    // simulation, vw_prod into a register
    wire [17:0] m6_pf0, m6_pf1;
`ifdef SYNTH
    MULT9X9 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
              .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_m6p0 (
        .A({1'b0, m4_sh[0]}), .B({4'd0, 1'b1, m4b_vs[0][7:4]}), .SIA(9'd0), .SIB(9'd0), .ASIGN(1'b1), .BSIGN(1'b1),
        .ASEL(1'b0), .BSEL(1'b0), .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(m6_pf0), .SOA(), .SOB());
    MULT9X9 #(.AREG(1'b1), .BREG(1'b1), .OUT_REG(1'b1), .PIPE_REG(1'b0), .ASIGN_REG(1'b0), .BSIGN_REG(1'b0),
              .SOA_REG(1'b0), .MULT_RESET_MODE("SYNC")) u_m6p1 (
        .A({1'b0, m4_sh[1]}), .B({4'd0, 1'b1, m4b_vs[1][7:4]}), .SIA(9'd0), .SIB(9'd0), .ASIGN(1'b1), .BSIGN(1'b1),
        .ASEL(1'b0), .BSEL(1'b0), .CE(1'b1), .CLK(clk), .RESET(1'b0), .DOUT(m6_pf1), .SOA(), .SOB());
`else
    reg [12:0] m6_pq0, m6_pq1;
    always @(posedge clk) begin m6_pq0 <= vw_prod(m5_sh[0], m5_vs[0]); m6_pq1 <= vw_prod(m5_sh[1], m5_vs[1]); end
    assign m6_pf0 = {5'd0, m6_pq0};
    assign m6_pf1 = {5'd0, m6_pq1};
`endif
    wire [12:0] m6_p0 = m6_pf0[12:0], m6_p1 = m6_pf1[12:0];
    wire [28:0] m1_diff0 = m1b_max[0] - m1b_sc[0], m1_diff1 = m1b_max[1] - m1b_sc[1];
    reg  [12:0] m3_r [0:1];                                       // rshift(dp, skap): dp < 2^33
    reg  [23:0] m4_tot [0:1];
    wire [23:0] m4_tsum [0:1];
    assign m4_tsum[0] = m4_tot[0] + m5_sh[0];
    assign m4_tsum[1] = m4_tot[1] + m5_sh[1];
    always @(*) for (int i = 0; i < 2; i = i + 1) begin
        m3_r[i] = (((((i == 0) ? m3_dp0 : m3_dp1) >> (SKAP - 1))) + 33'd1) >> 1;
        m4_tot[i] = tot[3 * i];
        for (int c = 1; c < 3; c = c + 1) if (m5_c == c) m4_tot[i] = tot[3 * i + c];
    end
    always @(posedge clk) begin
        m1_v <= 1'b0; a2b_we <= 1'b0;
        begin
            if (sm_go) begin
                sm_busy <= 1'b1; sm_t <= 0; sm_c <= 0; sm_more <= 1'b1;
                for (int i = 0; i < H; i = i + 1) tot[i] <= 0;
            end else if (sm_busy && sm_more) begin                // sm_more = (sm_t <= pos)
                m1_v <= 1'b1; m1_t <= sm_t[7:0]; m1_c <= sm_c;
                if (sm_c == 2) begin sm_c <= 0; sm_t <= sm_t + 9'd1; sm_more <= (sm_t[7:0] != pos); end
                else sm_c <= sm_c + 2'd1;
            end
            // m1: SCB[t] was read -> m1b: the lane's score, the largest and the value scale, registered
            m1b_v <= m1_v; m1b_t <= m1_t; m1b_c <= m1_c;
            for (int i = 0; i < 2; i = i + 1) begin m1b_max[i] <= m1_max[i]; m1b_sc[i] <= m1_sc[i]; m1b_vs[i] <= m1_vs[i]; end
            // m1b -> m2: the distance to the largest, capped
            m2_v <= m1b_v; m2_t <= m1b_t; m2_c <= m1b_c;
            // (the largest is at least the score: the difference is not negative)
            m2_diff[0] <= (|m1_diff0[28:17]) ? DIFF_LIM : m1_diff0[16:0];
            m2_diff[1] <= (|m1_diff1[28:17]) ? DIFF_LIM : m1_diff1[16:0];
            m2_vs[0] <= m1b_vs[0]; m2_vs[1] <= m1b_vs[1];
            // m2 -> m2b: * kap (S0, S1), whose operands went in at m2
            m2b_v <= m2_v; m2b_t <= m2_t; m2b_c <= m2_c;
            for (int i = 0; i < 2; i = i + 1) m2b_vs[i] <= m2_vs[i];
            // m2b -> m3
            m3_v <= m2b_v; m3_t <= m2b_t; m3_c <= m2b_c;
            for (int i = 0; i < 2; i = i + 1) m3_vs[i] <= m2b_vs[i];
            // m3 -> m4: d = min(rshift(dp, skap), 1023)
            m4_v <= m3_v; m4_t <= m3_t; m4_c <= m3_c;
            for (int i = 0; i < 2; i = i + 1) begin
                m4_d[i] <= (|m3_r[i][12:10]) ? 10'd1023 : m3_r[i][9:0];
                m4_vs[i] <= m3_vs[i];
            end
            // m4 -> m4b: d again (yosys moves a case table's address register to its output: this
            // one's D is a register, not the round and the clip)
            m4b_v <= m4_v; m4b_t <= m4_t; m4b_c <= m4_c;
            for (int i = 0; i < 2; i = i + 1) begin m4b_d[i] <= m4_d[i]; m4b_vs[i] <= m4_vs[i]; end
            // m4b -> m5: the share
            m5_v <= m4b_v; m5_t <= m4b_t; m5_c <= m4b_c;
            for (int i = 0; i < 2; i = i + 1) begin m5_sh[i] <= m4_sh[i]; m5_vs[i] <= m4b_vs[i]; end
            // m5 -> m6: its total, and the value weight's product
            m6_v <= m5_v; m6_t <= m5_t; m6_c <= m5_c;
            for (int i = 0; i < 2; i = i + 1) begin
                for (int c = 0; c < 3; c = c + 1) if (m5_c == c && m5_v) tot[3 * i + c] <= m4_tsum[i];
                m6_s[i] <= 8'sd5 + EV - ($signed({4'b0, m5_vs[i][3:0]}) - 8'sd4);
            end
            // m6 -> m7: the value weight's shift
            m7_v <= m6_v; m7_t <= m6_t; m7_c <= m6_c;
            for (int i = 0; i < 2; i = i + 1) begin
                m7_wpos[i] <= (m6_s[i] > 0);
                m7_wt[i] <= (m6_s[i] > 13) ? 13'd0 : (((i == 0) ? m6_p0 : m6_p1) >> (m6_s[i][3:0] - 4'd1));
                m7_wl[i] <= {8'd0, ((i == 0) ? m6_p0 : m6_p1)} << (-m6_s[i][1:0]);
            end
            // m7 -> m8: its rounding and clip
            m8_v <= m7_v; m8_t <= m7_t; m8_c <= m7_c;
            for (int i = 0; i < 2; i = i + 1)
                for (int c = 0; c < 3; c = c + 1) if (m7_c == c) sm_w[3 * i + c] <= m7_w[i];
            // m8: a position's 6 weights are in
            if (m8_v && m8_c == 2) begin
                a2b_we <= 1'b1; a2b_waddr <= m8_t;
                a2b_wdata <= {sm_w[5], sm_w[4], sm_w[3], sm_w[2], sm_w[1], sm_w[0]};
            end
            if (sm_busy && !sm_more && !m1_v && !m1b_v && !m2_v && !m2b_v && !m3_v && !m4_v && !m4b_v && !m5_v && !m6_v && !m7_v && !m8_v) sm_busy <= 1'b0;
        end
        if (reset) begin
            sm_busy <= 1'b0; m1b_v <= 1'b0; m2_v <= 1'b0; m2b_v <= 1'b0; m3_v <= 1'b0; m4_v <= 1'b0; m4b_v <= 1'b0; m5_v <= 1'b0; m6_v <= 1'b0; m7_v <= 1'b0; m8_v <= 1'b0;
        end      // (last: only what it names is reset)
    end
    // the divisions (Go << 11) / tot, head by head, one bit a cycle
    reg        dv_go, dv_busy;
    reg [2:0]  dv_h;
    reg [4:0]  dv_n;
    reg [27:0] dv_rem, dv_num;
    reg [20:0] dv_q;
    reg [20:0] ro [0:H-1];
    reg  [23:0] dv_d;                    // this head's tot (tot is still while the divider runs)
    wire [27:0] dv_try = {dv_rem[26:0], dv_num[27]};
    wire        dv_bit = (dv_try >= {4'd0, dv_d});
    // the next head's divisor and numerator, ready long before its turn (a head takes 28 cycles;
    // tot and go_ are still while the divider runs)
    reg [23:0] dv_dn;
    reg [27:0] dv_numn;
    always @(posedge clk)
        for (int c = 0; c < H - 1; c = c + 1) if (dv_h == c) begin dv_numn <= {1'b0, go_[c + 1], 11'd0}; dv_dn <= tot[c + 1]; end
    always @(posedge clk) begin
        if (dv_go) begin
            dv_busy <= 1'b1; dv_h <= 0; dv_n <= 5'd27; dv_rem <= 0; dv_num <= {1'b0, go_[0], 11'd0}; dv_q <= 0;
            dv_d <= tot[0];
        end else if (dv_busy) begin
            dv_rem <= dv_bit ? dv_try - {4'd0, dv_d} : dv_try;
            dv_q <= {dv_q[19:0], dv_bit};
            dv_num <= dv_num << 1;                                 // its bits, the top one first
            if (dv_n == 0) begin
                ro[dv_h] <= {dv_q[19:0], dv_bit};
                if (dv_h == H - 1) dv_busy <= 1'b0;
                else begin
                    dv_h <= dv_h + 3'd1; dv_n <= 5'd27; dv_rem <= 0; dv_q <= 0;
                    dv_num <= dv_numn; dv_d <= dv_dn;
                end
            end else dv_n <= dv_n - 5'd1;
        end
        if (reset) dv_busy <= 1'b0;      // (last: only what it names is reset)
    end
    // the output pass: u = clip(rshift(clip(vacc, 18 bits) * ro, so), 127), a value a cycle, into XB.
    // ro < 2^21 (tot >= 255): the product as two 18 x 12 halves, no 36 x 36 block
    reg        ao_go, ao_busy;
    reg [5:0]  ao_j;
    reg [2:0]  ao_l;                     // the lane (channel) of entry ao_j
    reg [2:0]  ao_h, ao_c;               // the head of entry ao_j, and the entry within it
    reg        o1_v, o1a_v, o1b_v, o1c_v, o2_v, o2b_v, o3_v;
    reg [5:0]  o1a_j;
    reg [2:0]  o1a_l;
    reg signed [23:0] o1a_vacc;
    reg [20:0] o1a_ro;
    reg [5:0]  o1c_j;
    reg [2:0]  o1c_l;
    reg [5:0]  o1_j, o1b_j, o2_j, o2b_j, o3_j;
    reg [2:0]  o1_l, o1b_l, o2_l, o2b_l, o3_l;
    reg signed [17:0] o1b_v18;
    reg [20:0] o1b_ro;
    reg [2:0]  o1_h;
    wire signed [28:0] o2_lo = mp0_r[28:0];   // (S0's and S1's output registers)
    wire signed [29:0] o2_hi = mp1_r[29:0];
    reg signed [41:0] o2b_p;
    reg [7:0]  o3_b;
    reg signed [23:0] o1_vacc;
    always @(*) begin
        o1_vacc = 0;
        o1_vacc = scb_q[24 * o1_l +: 24];
    end
    reg [20:0] o1_ro;
    always @(*) begin
        o1_ro = 0;
        for (int k = 0; k < H; k = k + 1) if (o1_h == k) o1_ro = ro[k];
    end
    wire signed [47:0] o1_vc = clip_sym(o1a_vacc, 17);           // the spec's ACC_LIM
    wire signed [17:0] o1_v18 = o1_vc[17:0];
    wire signed [26:0] ao_t = o2b_p >>> (SO - 1);
    wire signed [26:0] ao_r = (ao_t + 27'sd1) >>> 1;
    wire signed [47:0] ao_rc = clip_sym(ao_r, 7);
    // the output pass's end, a cycle late (not in the cycle it starts)
    reg ao_done_r;
    always @(posedge clk) ao_done_r <= !ao_go && ao_j == 36 && !(o1_v || o1a_v || o1b_v || o1c_v || o2_v || o2b_v || o3_v);
    always @(posedge clk) begin
        begin
            o1_v <= 1'b0;
            if (ao_go) begin ao_busy <= 1'b1; ao_j <= 0; ao_l <= 0; ao_h <= 0; ao_c <= 0; end
            else if (ao_busy && ao_j != 36) begin
                o1_v <= 1'b1; o1_j <= ao_j; o1_l <= ao_l; o1_h <= ao_h;
                ao_l <= ao_l + 3'd1;
                if (ao_l == 3'd7) begin
                    ao_j <= ao_j + 6'd1;
                    ao_c <= (ao_c == 5) ? 3'd0 : ao_c + 3'd1;
                    if (ao_c == 5) ao_h <= ao_h + 3'd1;
                end
            end
            // A1: VACC[j] is read: its lane, clipped, and the head's ro
            o1a_v <= o1_v; o1a_j <= o1_j; o1a_l <= o1_l; o1a_vacc <= o1_vacc; o1a_ro <= o1_ro;
            o1b_v <= o1a_v; o1b_j <= o1a_j; o1b_l <= o1a_l; o1b_v18 <= o1_v18; o1b_ro <= o1a_ro;
            // A1b -> A1c: the two halves of the product (S0, S1), whose operands went in at A1b
            o1c_v <= o1b_v; o1c_j <= o1b_j; o1c_l <= o1b_l;
            // A1c -> A2
            o2_v <= o1c_v; o2_j <= o1c_j; o2_l <= o1c_l;
            // A2: their sum
            o2b_v <= o2_v; o2b_j <= o2_j; o2b_l <= o2_l;
            o2b_p <= (o2_hi <<< 10) + o2_lo;
            // A3: shift and clip
            o3_v <= o2b_v; o3_j <= o2b_j; o3_l <= o2b_l;
            o3_b <= ao_rc[7:0];
            if (ao_busy && ao_done_r) ao_busy <= 1'b0;
        end
        if (reset) begin ao_busy <= 1'b0; o1_v <= 1'b0; o1a_v <= 1'b0; o1b_v <= 1'b0; o1c_v <= 1'b0; o2_v <= 1'b0; o2b_v <= 1'b0; o3_v <= 1'b0; end      // (last: only what it names is reset)
    end
    wire ao_write = o3_v;

    // the controller's busy, a cycle late: a request made on a stale "not busy" is held by the
    // controller until it is free (llm_sdram), so this only delays it
    reg sd_busy_r;
    always @(posedge clk) sd_busy_r <= sd_busy || reset;
    // the units' idle, a cycle late, with their start pulses (each wait also checks the pulse itself)
    reg nu_idle_r, kw_idle_r, eu_idle_r, sm_idle_r, ao_idle_r;
    always @(posedge clk) begin
        nu_idle_r <= !nu_busy && !nu_go;
        kw_idle_r <= !kw_busy && !kw_go;
        eu_idle_r <= !eu_busy && !eu_go && !(e1_v || e1a_v || e1b_v || e2_v || e2b_v || e3_v || e3s_v || e3b_v || e4_v || sqa_v || sq_v);
        sm_idle_r <= !sm_busy && !sm_go;
        ao_idle_r <= !ao_busy && !ao_go;
    end

    // ------------------------------------------------------------------
    // KW: this position's keys, values and scales, per user, to the SDRAM.
    // Per user two runs: its key row (3 scale words, KVW 72..74, then the
    // keys, 0..35) and its value row (36..71).
    // ------------------------------------------------------------------
    reg        kw_go, kw_busy;
    reg [2:0]  kw_u;
    reg [1:0]  kw_part;                  // 0 scales and keys, 1 values
    reg [5:0]  kw_i;                     // word being written
    reg        kw_wait;
    // each part's write address, ready long before its turn (a part is 36 or more words; kw_u and
    // kw_part change at a part's end, layer and pos long before KW runs): the cache table's rows
    // for this user, the next and user 0 registered, then the next part's address and the first's
    reg  [20:0] kvb_u, kvb_n, kvb_0;
    reg  [20:0] kw_voff;                 // KV_V_OFF + pos36
    reg  [20:0] kw_nxt, kw_a0;           // the next part's address, and user 0's keys'
    reg  [20:0] kw_wa;                   // this part's
    always @(posedge clk) begin
        kvb_u <= kv_base({kw_u, layer}); kvb_n <= kv_base({kw_u + 3'd1, layer}); kvb_0 <= kv_base({3'd0, layer});
        kw_voff <= KV_V_OFF + {2'd0, pos36};
        kw_nxt <= (kw_part == 2'd0) ? kvb_u + kw_voff : kvb_n + {2'd0, pos39};
        kw_a0 <= kvb_0 + {2'd0, pos39};
    end
    assign wr_data = kvw_q;
    assign wr_be = 4'b1111;
    // the KVW word of a part's word n
    function automatic [9:0] kw_addr(input [2:0] u, input [1:0] part, input [5:0] n);
        kw_addr = {u, 7'd0} + ((part == 2'd1) ? 10'd36 + n : (n < 3) ? 10'd72 + n : n - 10'd3);
    endfunction
    // the addresses of word kw_i and the one after it: loaded with the part's first two a cycle after
    // kw_i is set to 0 (from kw_u and kw_part, set in the same cycle; the controller's first wr_next
    // comes 5 or more cycles after wr_go), and stepped on each wr_next. Part 0 is words 72..74 then
    // 0..35, part 1 is 36..71.
    reg [9:0]  ka0, ka1;
    reg        kw_rst;
    function automatic [9:0] ka_succ(input [9:0] a);
        ka_succ = (a[6:0] == 7'd74) ? {a[9:7], 7'd0} : a + 10'd1;
    endfunction
    wire [9:0] ka_start = {kw_u, 7'd0} + ((kw_part == 2'd1) ? 10'd36 : 10'd72);
    always @(posedge clk) begin
        kw_rst <= !reset && (kw_go || (kw_busy && ((!kw_wait && !sd_busy_r && !rd_go) || (kw_wait && !wr_go && !sd_busy_r))));
        if (kw_rst) begin ka0 <= ka_start; ka1 <= ka_start + 10'd1; end
        else if (wr_next) begin ka0 <= ka1; ka1 <= ka_succ(ka1); end
    end
    always @(*) kvw_raddr = wr_next ? ka1 : ka0;
    always @(posedge clk) begin
        wr_go <= 1'b0;
        begin
            if (kw_go) begin
                kw_busy <= 1'b1; kw_u <= 0; kw_part <= 0; kw_i <= 0; kw_wait <= 1'b0;
                kw_wa <= kw_a0;
            end
            else if (kw_busy) begin
                if (wr_next) kw_i <= kw_i + 6'd1;
                if (!kw_wait && !sd_busy_r && !rd_go) begin
                    // kvw_q already holds word 0 of this part (its address has been kw_i = 0 since)
                    wr_go <= 1'b1; kw_wait <= 1'b1; kw_i <= 0;
                    wr_addr <= kw_wa;
                    wr_len  <= (kw_part == 2'd0) ? KV_KROW_W : 19'd36;
                end else if (kw_wait && !wr_go && !sd_busy_r) begin
                    kw_wait <= 1'b0; kw_i <= 0;
                    if (kw_part == 2'd1) begin
                        kw_part <= 0; kw_wa <= kw_nxt;                            // the next user's keys
                        if (kw_u == U - 1) kw_busy <= 1'b0; else kw_u <= kw_u + 3'd1;
                    end else begin kw_part <= kw_part + 2'd1; kw_wa <= kw_nxt; end              // its values
                end
            end
        end
        if (reset) begin kw_busy <= 1'b0; kw_wait <= 1'b0; end      // (last: only what it names is reset)
    end

    // ------------------------------------------------------------------
    // reads shared between units
    // ------------------------------------------------------------------
    always @(*) begin
        // RES: the norm (NU), or the PP (read at Q1, used at Q1b)
        res_raddr  = (nu_state == 3'd3) ? res_nu_a : res_pp_a;
        // DP-side reads
        qb_raddr   = au_u * 36 + d0_j;
        scb_raddr  = ao_busy ? {2'b0, ao_j} : (dp_kind == K_OUT) ? {2'b0, d2_j} : sm_t[7:0];   // (VACC: at d3, scb_qr at d3s)
        a2b_raddr  = cw_t;               // (d0_t's next value: a2b_q is at d0, a2b_sel at d1)
    end

    // ------------------------------------------------------------------
    // SQ: the program of one position
    // ------------------------------------------------------------------
    localparam Q_IDLE = 6'd0, Q_PLEN = 6'd1, Q_TOK0 = 6'd2, Q_ROT = 6'd3, Q_FHDR = 6'd4, Q_GE = 6'd5,
               Q_EMBM = 6'd6, Q_EMB = 6'd7, Q_EMBRUN = 6'd8, Q_HDR = 6'd9, Q_G1 = 6'd10, Q_N1 = 6'd11,
               Q_CK = 6'd12, Q_CQ = 6'd13, Q_KG = 6'd14, Q_QKV = 6'd15, Q_KW = 6'd16, Q_EMBW = 6'd17,
               Q_KEYS = 6'd18, Q_SM = 6'd19, Q_VALS = 6'd20, Q_AO = 6'd21, Q_WO = 6'd22, Q_G2 = 6'd23,
               Q_N2 = 6'd24, Q_W13 = 6'd25, Q_W2 = 6'd26, Q_G3 = 6'd27, Q_N3 = 6'd28, Q_CLSC = 6'd29,
               Q_CLSR = 6'd30, Q_NEXT = 6'd31, Q_NEXTW = 6'd32, Q_EMBW2 = 6'd33, Q_NEXTS = 6'd34, Q_NEXTS2 = 6'd35;
    (* fsm_encoding = "one-hot" *)
    reg [5:0]  q_state;
    reg        q_hold;                   // the first cycle after a state change or a stream: the request's registers settle
    reg        q_issued;                 // this state's stream (or job) has been started
    reg [2:0]  q_u;                      // user, where a state loops over users
    // (NU's part from nu_idle_r, its busy a cycle late: NU starts only from nu_go, which is here
    // as it is, so this is never idle sooner than the unregistered terms would be, at most a cycle later)
    wire       q_idle = !dp_busy && !au_busy && !pp_busy && !hj_busy && nu_idle_r && !nu_go && !eu_busy && !eu_go
                     && !sm_busy && !sm_go && !dv_busy && !dv_go && !ao_busy && !ao_go && !kw_busy && !kw_go;
    // ready: the stream is in and every unit is done; registered (a cycle later), which is safe
    // because each use of it is under q_issued, and it is 0 in the cycle after an issue
    wire       q_ready_c = q_issued && sr_done && !rd_go && !sr_flush && q_idle;
    reg        q_ready;
    always @(posedge clk) q_ready <= q_ready_c && !reset;
    // the position's multiples, kept as it advances
    reg [18:0] pos24, pos36, pos39;
    // the input word's row: its chunk, and the row's two parts, registered (Q_EMBW2 and Q_EMBM
    // give them their cycles; Q_EMB adds them)
    reg [20:0] q_chunk_r, emb_p1, emb_p2;
    wire [7:0] q_cb = 8'd16 * ({5'd0, layer} + 8'd1);
    // where user q_u's word's row is
    // user q_u's word: its row's table and place, registered (Q_EMBW gives them a cycle to settle)
    wire [12:0] q_tok = tok[q_u];
    reg         q_common;
    reg  [12:0] q_r;
    always @(posedge clk) begin q_common <= (q_tok < COMMON); q_r <= (q_tok < COMMON) ? q_tok : q_tok - COMMON; end
    wire [20:0] q_chunk = q_common ? A_CLS_C + mulk(q_r[11:10], CLSC_CHUNK_W) : A_CLS_R + mulk(q_r[11:10], CLSR_CHUNK_W);
    wire [8:0]  q_mw = q_common ? (q_r[11:10] == CLSC_LAST ? CLSC_LAST_MW : 256) : (q_r[11:10] == CLSR_LAST ? CLSR_LAST_MW : 256);
    reg  [20:0] q_kvbase;                // kv_base({q_u, layer}): loaded where Q_KEYS is entered (Q_KW, Q_AO)
    // each state's stream request, worked out from the state and registered: the issue then
    // only loads rd_addr, rd_len and sr_mode from registers (q_hold gives them their cycle)
    reg [3:0]  rq_mode_c, rq_mode;
    reg [15:0] rq_oh, rq_oh_c;
    reg [20:0] rqa_addr_c, rqb_addr_c, rq_addr_a, rq_addr_b;     // two halves of the table, OR'd at the issue
    reg [18:0] rqa_len_c, rqb_len_c, rq_len_a, rq_len_b;
    always @(*) begin
        rq_mode_c = SR_NONE; rq_oh_c = 16'd1 << SR_NONE; rqa_addr_c = 21'd0; rqa_len_c = 19'd0; rqb_addr_c = 21'd0; rqb_len_c = 19'd0;
        case (q_state)
            Q_PLEN:   begin rq_mode_c = SR_PLEN; rq_oh_c = 16'd1 << SR_PLEN; rqa_addr_c = A_PLEN; rqa_len_c = 4; end
            Q_TOK0:   begin rq_mode_c = SR_PROMPT; rq_oh_c = 16'd1 << SR_PROMPT; rqa_addr_c = A_PROMPT + q_u * 128; rqa_len_c = 1; end
            Q_ROT:    begin rq_mode_c = SR_ROT; rq_oh_c = 16'd1 << SR_ROT; rqa_addr_c = A_ROT + pos24; rqa_len_c = 24; end
            Q_FHDR:   begin rq_mode_c = SR_FHDR; rq_oh_c = 16'd1 << SR_FHDR; rqa_addr_c = A_HDR; rqa_len_c = 4; end
            Q_GE:     begin rq_mode_c = SR_G; rq_oh_c = 16'd1 << SR_G; rqa_addr_c = A_GE; rqa_len_c = 144; end
            Q_EMBM:   begin rq_mode_c = SR_EMBM; rq_oh_c = 16'd1 << SR_EMBM; rqa_addr_c = q_chunk_r + q_r[9:2]; rqa_len_c = 1; end
            Q_EMB:    begin rq_mode_c = SR_EMB; rq_oh_c = 16'd1 << SR_EMB; rqa_addr_c = emb_p1 + emb_p2; rqa_len_c = q_common ? 72 : 36; end
            Q_HDR:    begin rq_mode_c = SR_HDR; rq_oh_c = 16'd1 << SR_HDR; rqa_addr_c = lbase + O_HDR; rqa_len_c = 8; end
            Q_G1:     begin rq_mode_c = SR_G; rq_oh_c = 16'd1 << SR_G; rqa_addr_c = lbase + O_G1; rqa_len_c = 144; end
            Q_CK:     begin rq_mode_c = SR_CK; rq_oh_c = 16'd1 << SR_CK; rqa_addr_c = lbase + O_CK; rqa_len_c = 144; end
            Q_CQ:     begin rq_mode_c = SR_CQ; rq_oh_c = 16'd1 << SR_CQ; rqa_addr_c = lbase + O_CQ; rqa_len_c = 144; end
            Q_KG:     begin rq_mode_c = SR_KG; rq_oh_c = 16'd1 << SR_KG; rqb_addr_c = lbase + O_KAP; rqb_len_c = 8; end
            Q_QKV:    begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = lbase + O_QKV; rqb_len_c = W_QKV; end
            Q_KEYS:   begin rq_mode_c = SR_K; rq_oh_c = 16'd1 << SR_K; rqb_addr_c = q_kvbase; rqb_len_c = pos39 + KV_KROW_W; end
            Q_VALS:   begin rq_mode_c = SR_V; rq_oh_c = 16'd1 << SR_V; rqb_addr_c = rq_kvv; rqb_len_c = pos36 + 19'd36; end
            Q_WO:     begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = lbase + O_WO; rqb_len_c = W_WO; end
            Q_G2:     begin rq_mode_c = SR_G; rq_oh_c = 16'd1 << SR_G; rqb_addr_c = lbase + O_G2; rqb_len_c = 144; end
            Q_W13:    begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = lbase + O_W13; rqb_len_c = W_W13; end
            Q_W2:     begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = lbase + O_W2; rqb_len_c = W_W2; end
            Q_G3:     begin rq_mode_c = SR_G; rq_oh_c = 16'd1 << SR_G; rqb_addr_c = A_G3; rqb_len_c = 144; end
            Q_CLSC:   begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = A_CLS_C; rqb_len_c = W_CLSC; end
            Q_CLSR:   begin rq_mode_c = SR_MAT; rq_oh_c = 16'd1 << SR_MAT; rqb_addr_c = A_CLS_R; rqb_len_c = W_CLSR; end
            Q_NEXT:   if (nx_more) begin rq_mode_c = SR_PROMPT; rq_oh_c = 16'd1 << SR_PROMPT; rqb_addr_c = rq_prm; rqb_len_c = 1; end
            default: ;
        endcase
    end
    // the matrix's parameters, with the request (registered with it; loaded at the stream's issue)
    reg [12:0] rqm_rows_c, rqm_rows;
    reg [6:0]  rqm_rw_c, rqm_rw;
    reg        rqm_int8_c, rqm_int8, rqm_reg_c, rqm_reg;
    reg [2:0]  rqm_pp_c, rqm_pp;
    always @(*) begin
        rqm_rows_c = 13'd288; rqm_rw_c = 7'd36; rqm_int8_c = 1'b0; rqm_reg_c = 1'b0; rqm_pp_c = P_RES;
        case (q_state)
            Q_QKV:  begin rqm_rows_c = 13'd864; rqm_pp_c = P_QKV; end
            Q_W13:  begin rqm_rows_c = 13'd1536; rqm_pp_c = P_W13; end
            Q_W2:   begin rqm_rw_c = 7'd96; rqm_reg_c = 1'b1; end
            Q_CLSC: begin rqm_rows_c = 13'd3584; rqm_rw_c = 7'd72; rqm_int8_c = 1'b1; rqm_pp_c = P_CLS; end
            Q_CLSR: begin rqm_rows_c = 13'd3416; rqm_pp_c = P_CLS; end
            default: ;                   // Q_WO: 288 rows of 36 words into the residual
        endcase
    end
    always @(posedge clk) begin
        rqm_rows <= rqm_rows_c; rqm_rw <= rqm_rw_c; rqm_int8 <= rqm_int8_c; rqm_reg <= rqm_reg_c; rqm_pp <= rqm_pp_c;
    end
    reg nx_more;                         // Q_NEXT: user q_u's prompt has a word after pos (2 cycles after q_u)
    reg [8:0]  pos1, plen_q;
    reg [20:0] rq_kvv, rq_prm;
    reg nx_last;                         // Q_NEXTW: pos is the run's last position
    reg nxw_step;
    // the issue: the registered request is the current state's (q_hold has given it its cycle),
    // and no stream is out; one LUT, so rd_addr, rd_len and sr_mode load from registers on it
    wire rq_go = !rq_oh[SR_NONE] && !q_issued && !q_hold && !sd_busy_r;
    always @(posedge clk) begin
        rq_mode <= rq_mode_c; rq_oh <= rq_oh_c;
        rq_addr_a <= rqa_addr_c; rq_addr_b <= rqb_addr_c; rq_len_a <= rqa_len_c; rq_len_b <= rqb_len_c;
        nx_last <= (pos + 8'd1 == steps);
        nxw_step <= (q_u == U - 1) && !nx_last;              // Q_NEXTW: the last user, not the last position
        pos1 <= pos + 9'd1; plen_q <= plen[q_u];
        rq_kvv <= q_kvbase + KV_V_OFF;                          // Q_VALS's row (q_u set long before)
        rq_prm <= A_PROMPT + q_u * 128 + (pos1 >> 1);           // Q_NEXT's word (q_u set 2+ cycles before)
        nx_more <= (pos1 < plen_q);
        q_chunk_r <= q_chunk;
        emb_p1 <= q_chunk_r + q_mw;
        emb_p2 <= q_common ? mulk(q_r[9:0], 72) : mulk(q_r[9:0], 36);
    end
    // a state change, and the end of a state's stream: both hold the next issue for a cycle
    task automatic go_to(input [5:0] st);
        begin q_state <= st; q_hold <= 1'b1; end
    endtask
    task automatic stream_done;          // (q_issued is cleared below, on q_ready, for every state)
        begin q_hold <= 1'b1; end
    endtask
    task automatic issue_rq;
        begin
            rd_go <= 1'b1; rd_addr <= rq_addr_a | rq_addr_b; rd_len <= rq_len_a | rq_len_b; sr_mode <= rq_mode; sr_oh <= rq_oh;
            q_issued <= 1'b1;
            // the DP's kind: a matrix, the keys (scores) or the values (the weighted sum)
            if (rq_oh[SR_K]) begin dp_kind <= K_SC; dp_int8 <= 1'b0; end
            if (rq_oh[SR_V]) begin dp_kind <= K_OUT; dp_int8 <= 1'b0; end
            if (rq_oh[SR_MAT]) begin
                mat_rows <= rqm_rows; mat_rw <= rqm_rw; mat_rwm1 <= rqm_rw - 7'd1; dp_int8 <= rqm_int8;
                dp_region <= rqm_reg; dp_kind <= K_MAT; pp_mode <= rqm_pp;
                layer_w2 <= rqm_reg;                               // (w2's rows are the only ones from XB's region 1)
                pp_sh <= (q_state == Q_CLSC) ? shc : shr; pp_base <= (q_state == Q_CLSR) ? COMMON : 13'd0;
            end
        end
    endtask
    task automatic mark(input [7:0] id);
        begin ckpt <= 1'b1; ckpt_id <= id; ckpt_pos <= pos; end
    endtask
    always @(posedge clk) begin
        q_hold <= 1'b0;
        rd_go <= 1'b0; nu_go <= 1'b0; eu_go <= 1'b0; sm_go <= 1'b0; dv_go <= 1'b0; ao_go <= 1'b0; kw_go <= 1'b0;
        ckpt <= 1'b0; tok_valid <= 1'b0;
        if (q_issued && q_ready) q_issued <= 1'b0;
        if (rq_go && !reset) issue_rq();
        case (q_state)
            Q_IDLE: if (start) begin
                running <= 1'b1; steps <= nsteps; pos <= 0; pos24 <= 0; pos36 <= 0; pos39 <= 0;
                stream_done(); go_to(Q_PLEN);
            end
            Q_PLEN: if (q_issued && q_ready) begin stream_done(); q_u <= 0; go_to(Q_TOK0); end
            Q_TOK0: if (!q_issued) begin
                        if (rq_go) begin au_u <= q_u; sr_prompt_half <= 0; end
                    end else if (q_ready) begin
                        stream_done(); tok[q_u] <= sr_prompt_row;
                        if (q_u == U - 1) go_to(Q_ROT); else q_u <= q_u + 3'd1;
                    end
            // ---- one position
            Q_ROT: if (q_issued && q_ready) begin stream_done(); go_to(Q_FHDR); end
            Q_FHDR: if (q_issued && q_ready) begin stream_done(); go_to(Q_GE); end
            Q_GE: if (q_issued && q_ready) begin stream_done(); q_u <= 0; go_to(Q_EMBW); end
            Q_EMBW: go_to(Q_EMBW2);         // q_common, q_r follow the new q_u
            Q_EMBW2: go_to(Q_EMBM);         // q_chunk_r follows them
            Q_EMBM: if (!q_issued) begin
                        if (rq_go) begin
                            sr_m_byte <= q_r[1:0];
                        end
                    end else if (q_ready) begin stream_done(); go_to(Q_EMB); end
            Q_EMB: if (!q_issued) begin
                       if (rq_go) begin
                           sr_emb8 <= q_common;
                       end
                   end else if (q_ready) begin
                       stream_done(); eu_go <= 1'b1; eu_u <= q_u; eu_int8 <= q_common;
                       eu_she <= q_common ? shec : sher; eu_sh3 <= (q_common ? shec[2:0] : sher[2:0]) - 3'd7;
                       go_to(Q_EMBRUN);
                   end
            Q_EMBRUN: if (!eu_go && eu_idle_r) begin
                          if (q_u == U - 1) begin
                              mark(8'd1); layer <= 0; lbase <= A_LAYER0; go_to(Q_HDR);
                          end else begin q_u <= q_u + 3'd1; go_to(Q_EMBW); end
                      end
            // ---- a layer
            Q_HDR: if (q_issued && q_ready) begin stream_done(); go_to(Q_G1); end
            Q_G1: if (q_issued && q_ready) begin stream_done(); nu_go <= 1'b1; nu_s2 <= n1s2; go_to(Q_N1); end
            Q_N1: if (!nu_go && nu_idle_r) begin mark(q_cb); go_to(Q_CK); end
            Q_CK: if (q_issued && q_ready) begin stream_done(); go_to(Q_CQ); end
            Q_CQ: if (q_issued && q_ready) begin
                      stream_done(); go_to(Q_KG);
                      
                  end
            Q_KG: if (q_issued && q_ready) begin stream_done(); go_to(Q_QKV); end
            Q_QKV: if (q_issued && q_ready) begin
                       stream_done(); mark(q_cb + 8'd1); kw_go <= 1'b1; go_to(Q_KW);
                   end
            Q_KW: if (!kw_go && kw_idle_r) begin q_u <= 0; q_kvbase <= kv_base({3'd0, layer}); go_to(Q_KEYS); end
            // ---- attention, user by user
            Q_KEYS: if (!q_issued) begin
                        if (rq_go) begin au_u <= q_u; end
                    end
                    else if (q_ready) begin stream_done(); sm_go <= 1'b1; go_to(Q_SM); end
            Q_SM: if (!sm_go && sm_idle_r) begin dv_go <= 1'b1; go_to(Q_VALS); end
            Q_VALS: if (q_issued && q_ready) begin stream_done(); ao_go <= 1'b1; go_to(Q_AO); end
            Q_AO: if (!ao_go && ao_idle_r) begin
                      if (q_u == U - 1) begin
                          mark(q_cb + 8'd2); go_to(Q_WO);
                         
                      end else begin q_u <= q_u + 3'd1; q_kvbase <= kv_base({q_u + 3'd1, layer}); go_to(Q_KEYS); end
                  end
            Q_WO: if (q_issued && q_ready) begin stream_done(); mark(q_cb + 8'd3); go_to(Q_G2); end
            Q_G2: if (q_issued && q_ready) begin stream_done(); nu_go <= 1'b1; nu_s2 <= n2s2; go_to(Q_N2); end
            Q_N2: if (!nu_go && nu_idle_r) begin
                      mark(q_cb + 8'd4); go_to(Q_W13); 
                  end
            Q_W13: if (q_issued && q_ready) begin
                       stream_done(); mark(q_cb + 8'd5); go_to(Q_W2);
                      
                   end
            Q_W2: if (q_issued && q_ready) begin
                      stream_done(); mark(q_cb + 8'd6);
                      if (layer == 5) go_to(Q_G3);
                      else begin layer <= layer + 3'd1; lbase <= lbase + LAYER_W; go_to(Q_HDR); end
                  end
            // ---- the word scores
            Q_G3: if (q_issued && q_ready) begin stream_done(); nu_go <= 1'b1; nu_s2 <= n3s2; go_to(Q_N3); end
            Q_N3: if (!nu_go && nu_idle_r) begin
                      mark(8'd112); go_to(Q_CLSC); 
                     
                  end
            Q_CLSC: if (q_issued && q_ready) begin
                        stream_done(); go_to(Q_CLSR);
                       
                    end
            Q_CLSR: if (q_issued && q_ready) begin stream_done(); mark(8'd113); q_u <= 0; go_to(Q_NEXTS); end
            // ---- each user's next word: its prompt's, or the likeliest
            Q_NEXTS: go_to(Q_NEXTS2);           // plen_q follows the new q_u
            Q_NEXTS2: go_to(Q_NEXT);            // nx_more follows plen_q
            Q_NEXT: if (q_hold) begin end           // its request follows nx_more
                    else if (nx_more) begin
                        if (!q_issued) begin
                            if (rq_go) begin
                                au_u <= q_u; sr_prompt_half <= pos[0] ? 2'd0 : 2'd1;
                            end
                        end else if (q_ready) begin stream_done(); tok[q_u] <= sr_prompt_row; go_to(Q_NEXTW); end
                    end else begin tok[q_u] <= arg[q_u]; go_to(Q_NEXTW); end
            Q_NEXTW: begin
                if (nxw_step) begin pos <= pos + 8'd1; pos24 <= pos24 + 19'd24; pos36 <= pos36 + 19'd36; pos39 <= pos39 + KV_KROW_W; end
                tok_valid <= 1'b1; tok_user <= q_u; tok_row <= tok[q_u]; tok_pos <= pos;
                if (q_u == U - 1) begin
                    if (nx_last) begin running <= 1'b0; go_to(Q_IDLE); end
                    else begin
                        go_to(Q_ROT);
                    end
                    q_u <= 0;
                end else begin q_u <= q_u + 3'd1; go_to(Q_NEXTS); end
            end
            default: go_to(Q_IDLE);
        endcase
        if (reset) begin
            go_to(Q_IDLE); running <= 1'b0; q_issued <= 1'b0; stream_done(); sr_mode <= SR_NONE; sr_oh <= 16'd1 << SR_NONE;
        end      // (last: only what it names is reset)
    end
endmodule

// a + b, or a - b when sub: one carry chain in the Gowin ALU's add/subtract mode,
// where an adder, a subtractor and a mux would be two chains and a LUT a bit
module llm_addsub #(parameter W = 18) (
    input  wire signed [W-1:0] a,
    input  wire signed [W-1:0] b,
    input  wire                sub,
    output wire signed [W-1:0] y
);
`ifdef SYNTH
    wire [W:0] c;
    assign c[0] = sub;
    genvar i;
    for (i = 0; i < W; i = i + 1) begin : s
        ALU #(.ALU_MODE(2)) alu (.I0(a[i]), .I1(b[i]), .I3(~sub), .CIN(c[i]), .COUT(c[i + 1]), .SUM(y[i]));
    end
`else
    assign y = sub ? a - b : a + b;
`endif
endmodule
