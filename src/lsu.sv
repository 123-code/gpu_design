`default_nettype none
`timescale 1ns/1ns

module lsu #(
    parameter ADDR_BITS = 23,         // global byte address = {7-bit page, 16-bit register}
    parameter DATA_BITS = 16          // register-side datapath width; memory stays byte-wide
) (//clock, reset and enable wires
    input wire clk,
    input wire reset,
    input wire enable,
    input wire thread_active,
    input wire warp_active, // NEW: Warp-level masking            // Is this thread awake?
    input wire [3:0] core_state,         // 4-bit pipeline phase from the scheduler

    // Control Pins (From Decoder) tells which operation to perform
    input wire decoded_mem_read,         // 1 = LDR load instruction
    input wire decoded_mem_write,        // 1 = STR store instruction
    input wire decoded_base_add,         // 1 = ADDB  read window (read base  += immediate)
    input wire decoded_wbase_add,        // 1 = WBASE slide read window forward (write base += immediate)
    input wire decoded_shared,           // 1 = LDS/STS: the shared-memory address space
    input wire decoded_global,           // 1 = LDG/STG: global (SDRAM) memory, via the L1
    input wire decoded_gpage,            // 1 = GPAGE: rs is this lane's global page
    input wire [DATA_BITS-1:0] decoded_immediate,  // amount to add to a base

    // Data Pins (From Registers)
    input wire [DATA_BITS-1:0] rs,       // data that determines the address
    input wire [DATA_BITS-1:0] rt,       // data target register (only low 8 bits hit byte-wide memory)

    // Highway to Arbiter/FIFO (reads)
    output reg mem_valid,                // LSU requests data"
    output reg [ADDR_BITS-1:0] mem_addr,//memory address to be read from the LSU
    output reg [1:0] mem_space,          // 0 = main, 1 = shared, 2 = global memory
    output reg [7:0] mem_write_data,
    input wire mem_ready,                // "flag from memory controller indicating the data has been sent"
    input wire [15:0] mem_read_data,     // byte (main, zero-extended) or halfword (shared)

    // Write REQUEST to the per-core write arbiter (STR to a non-MMIO address).
    // we_req is HELD until the arbiter grants this lane (wgrant), serializing all
    // lanes' writes onto main_memory's single write port. (Was a direct 1-cycle
    // port pulse hardwired to lane 0; now EVERY lane can write its own result.)
    output reg                  we_req,
    output reg [ADDR_BITS-1:0]  waddr,
    output reg [15:0]           wdata,    // main memory stores the low byte
    output reg [1:0]            we_space, // 0 = main, 1 = shared, 2 = global memory
    input  wire                 wgrant,   // 1-cycle ack from the write arbiter

    // Memory-mapped emit (STR to offset 63 -> UART TX). Handshake throttles the
    // GPU to UART speed: emit_valid holds until emit_ready, stalling the scheduler.
    output reg       emit_valid,//LSU tries to send a byte to UART
    output reg [7:0] emit_data,//data to be sent to UART
    input  wire      emit_ready,//UART accepts the data

    output reg [6:0] gpage,              // upper bits of this lane's global addresses

    // Output back to Thread
    output reg [1:0] lsu_state,          // broadcasts LSU state to scheduler
    output reg [DATA_BITS-1:0] lsu_out   // data goes to this register when read is finished (zero-extended byte)
);

    localparam MMIO_TX = 8'd63;          // reserved offset -> UART TX register

    // Data-memory base pointers. LDR address = base + rs; STR address = wbase + rs.
    // Two independent pointers let a kernel READ one region (e.g. the image) and
    // WRITE another (e.g. the conv feature map) without reloading constants.
    // Both move in small ADDB/WBASE steps (forward only).
    reg [DATA_BITS-1:0] base;    // read base  (ADDB)
    reg [DATA_BITS-1:0] wbase;   // write base (WBASE)
    // Registers hold 16 bits and the SDRAM is 8 MB, so global addresses take
    // their upper 7 bits from a per-lane page register (GPAGE, 0 at reset).
    localparam PB = ADDR_BITS - DATA_BITS;
    wire [ADDR_BITS-1:0] g_addr = {gpage[PB-1:0], rs};
    wire [DATA_BITS-1:0] r_addr = base + rs;
    wire [DATA_BITS-1:0] w_addr = wbase + rs;
    reg active_is_read;
    reg active_is_write;
    reg active_is_shared;
    reg active_is_global;

    always @(posedge clk) begin
        if (reset) begin
            lsu_state <= 2'b00;
            lsu_out <= 0;
            base <= 0;
            wbase <= 0;
            gpage <= 7'd0;
            
            emit_valid <= 0;
            emit_data <= 0;

            mem_valid <= 0;
            mem_addr <= '0;
            mem_space <= 0;
            we_space <= 0;
            active_is_shared <= 0;
            active_is_global <= 0;
            
            we_req <= 0;
            waddr <= '0;
            wdata <= 0;

            active_is_read <= 0;
            active_is_write <= 0;
        end else if (enable) begin
            // Base pointers only update if THIS warp is active and in UPDATE state
            if (decoded_base_add && core_state == 4'b0111 && warp_active)
                base <= base + decoded_immediate;
            if (decoded_wbase_add && core_state == 4'b0111 && warp_active)
                wbase <= wbase + decoded_immediate;
            // GPAGE is a register value, so (unlike the uniform bases) a lane
            // that is masked off keeps its own page.
            if (decoded_gpage && core_state == 4'b0111 && warp_active && thread_active)
                gpage <= rs[6:0];

            case (lsu_state)
                // ---- 00 IDLE: wake at REQUEST, capture read/write intent ----
                // Do NOT form the address yet: rs/rt are latched by the register
                // file AT REQUEST, so they only become valid next cycle. Issuing
                // here would use the previous instruction's operands (a load-use
                // hazard). Defer the actual issue to state 01.
                2'b00: if (core_state == 4'b0100 && thread_active && warp_active) begin
                    active_is_shared <= decoded_shared;
                    active_is_global <= decoded_global;
                    if (decoded_mem_read) begin
                        active_is_read  <= 1'b1;
                        active_is_write <= 1'b0;
                        lsu_state       <= 2'b01;
                    end else if (decoded_mem_write) begin
                        active_is_read  <= 1'b0;
                        active_is_write <= 1'b1;
                        lsu_state       <= 2'b01;
                    end
                end

                // ---- 01 ISSUE: rs/rt are valid now -> form the address/data ----
                2'b01: begin
                    if (active_is_read) begin
                        // LDS addresses shared memory directly (no base);
                        // LDR is base-relative into main memory.
                        // LDG addresses global memory: page and register.
                        mem_valid <= 1'b1;
                        mem_space <= active_is_global ? 2'd2 : {1'b0, active_is_shared};
                        mem_addr  <= active_is_global ? g_addr
                                   : active_is_shared ? {{PB{1'b0}}, rs}
                                   :                    {{PB{1'b0}}, r_addr};
                        lsu_state <= 2'b10;
                    end else begin
                        if (active_is_shared || active_is_global) begin
                            we_req    <= 1'b1;             // STS / STG: halfword
                            we_space  <= active_is_global ? 2'd2 : 2'd1;
                            waddr     <= active_is_global ? g_addr : {{PB{1'b0}}, rs};
                            wdata     <= rt;
                            lsu_state <= 2'b10;
                        end else if (rs == MMIO_TX) begin
                            emit_valid <= 1'b1;            // offset 63 -> UART TX
                            emit_data  <= rt[7:0];         // byte-wide UART
                            lsu_state  <= 2'b10;
                        end else begin
                            we_req    <= 1'b1;             // request a BRAM write
                            we_space  <= 2'd0;
                            waddr     <= {{PB{1'b0}}, w_addr};
                            wdata     <= rt;               // byte-wide memory: low byte lands
                            lsu_state <= 2'b10;            // wait for the arbiter grant
                        end
                    end
                end

                // ---- 10 WAIT: read->mem_ready, emit->emit_ready, write->wgrant ----
                2'b10: begin
                    if (active_is_read) begin
                        if (mem_ready) begin
                            mem_valid <= 1'b0;
                            lsu_out   <= mem_read_data;  // byte zero-extended, or a shared halfword
                            lsu_state <= 2'b11;
                        end
                    end else if (emit_valid) begin
                        if (emit_ready) begin
                            emit_valid <= 1'b0;
                            lsu_state  <= 2'b11;
                        end
                    end else begin
                        // memory write: hold we_req until the arbiter grants us
                        if (wgrant) begin
                            we_req    <= 1'b0;
                            lsu_state <= 2'b11;
                        end
                    end
                end

                // ---- 11 DONE: hold until this warp's UPDATE, then re-arm ----
                2'b11: if (warp_active && core_state == 4'b0111) lsu_state <= 2'b00;
            endcase
        end
    end
endmodule