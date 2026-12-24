`default_nettype none
`timescale 1ns/1ns

//stack bytres neatly into sram 
//
// Two kinds of frame, told apart by the instr_size field:
//
//   run frame  : [instr_size | gridDim<<9][data_size | flags][program][payload]
//                instr_size <= 256. The payload lands at address 0 (of the data
//                memories, or of global memory with flag bit 15) and the GPU
//                starts.
//   load frame : [511][data_size | bit 15][address, 3 bytes][payload]
//                The payload lands at `address` and nothing starts; the next
//                frame may follow at once. This is how a host fills the 8 MB
//                of global memory: weights go in as many load frames as they
//                need, then a run frame launches the kernel that uses them.
//
// All fields are little-endian.

module dma_controller #(
    //13 wires for the addresses
    parameter ADDR_BITS     = 13
) (
    input  wire                 clk,
    input  wire                 reset,    

    // ---- from the UART receiver (uart_rx.sv) ----
    input  wire [7:0]           rx_byte,
    input  wire                 rx_valid,      // 1-cycle pulse per received byte, when it spikes, the dma drives ports to put the byte in sram

    // ---- GPU handshake ----
    input  wire                 gpu_done,      // dma does not listen to uart, until the gpu moves this wire to 1
    output reg                  gpu_start,     //spikes to 1 once DMA writes the fnall payload byte

    // _memory write ports the dma drives
    output reg                  mem_we,   //spikes to one, for one clock cycle, sram saves memwdata into memwaddr
    output wire [ADDR_BITS-1:0] mem_waddr, //write address, defining location in sram
    output reg  [7:0]           mem_wdata, //8 bit wire carrying the pixel 

    // ---- instruction memory write ports ----
    output reg                  instr_we,
    output reg  [7:0]           instr_waddr,
    output reg  [15:0]          instr_wdata,

    // ---- global-memory payload (header data_size bit 15): one byte per pulse,
    //      at g_addr / mem_wdata, instead of mem_we ----
    output reg                  g_we,
    output wire [22:0]          g_addr,

    // ---- launch config: gridDim from the header (see S_HEADER_INSTR_H) ----
    output reg  [7:0]           grid_dim,
    output wire                 cluster,       // header data_size bit 14: cluster launch

    // ---- status: high while the DMA owns the write port ----
    output reg                  loading
);
//we have 4 headers with metadata on the incoming data and incoming instruction. high and low bytes
//header cna be looked as the metadata used by the dma to order incoming data
    localparam S_HEADER_INSTR_L = 3'd0,
               S_HEADER_INSTR_H = 3'd1,
               S_HEADER_DATA_L  = 3'd2,
               S_HEADER_DATA_H  = 3'd3,
               S_LOAD_INSTR     = 3'd4,
               S_LOAD_DATA      = 3'd5,
               S_RUN            = 3'd6,
               S_LOAD_ADDR      = 3'd7;   // load frame: the 3 address bytes

    reg [2:0]            state;
    reg [ADDR_BITS-1:0]  wptr;          // instruction words received
    reg [23:0]           ptr;           // where the next payload byte goes
    reg [13:0]           left;          // payload bytes still to come
    reg [1:0]            addr_n;        // load frame: address bytes received
    reg [22:0]           waddr_r;       // address of the byte being written
    assign mem_waddr = waddr_r[ADDR_BITS-1:0];
    assign g_addr    = waddr_r;
    reg                  gpu_done_d;    // for rising-edge detection of gpu_done
    
    reg [15:0]           instr_size;    // How many 16-bit instruction WORDS
    reg [15:0]           data_size;     // How many bytes of data (bit 15: to global memory,
                                        //  bit 14: cluster launch)
    assign cluster = data_size[14];
    wire                 load_only = (instr_size[8:0] == 9'd511);
    
    reg [15:0]           instr_wdata_reg; // Holds the first half of a 16-bit instruction
    reg                  byte_toggle;     // 0 = low byte, 1 = high byte

    always @(posedge clk) begin
    //force things to their default states to avoid randomness pulling in erroneous states
        if (reset) begin
            state     <= S_HEADER_INSTR_L;
            wptr      <= '0;
            gpu_start <= 1'b0;
            loading   <= 1'b0;
            mem_we    <= 1'b0;
            instr_we  <= 1'b0;
            instr_waddr <= 8'd0;
            byte_toggle <= 1'b0;
            gpu_done_d <= 1'b0;
            grid_dim   <= 8'd0;
            g_we       <= 1'b0;
        end else begin
            gpu_done_d <= gpu_done;
            gpu_start  <= 1'b0;          // 1-cycle pulse by default
            mem_we     <= 1'b0;
            instr_we   <= 1'b0;
            g_we       <= 1'b0;

            case (state)
                // ============================================================
                // HEADER: Receive the 4-byte size header
                // ============================================================
                S_HEADER_INSTR_L: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        instr_size[7:0] <= rx_byte;
                        state <= S_HEADER_INSTR_H;
                    end
                end

                S_HEADER_INSTR_H: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        // The program is at most 256 words, so instr_size only
                        // needs bits [8:0]. Bits [15:9] carry the launch's
                        // gridDim (0 = legacy: one block per core).
                        instr_size[15:8] <= {7'd0, rx_byte[0]};
                        grid_dim         <= {1'b0, rx_byte[7:1]};
                        state <= S_HEADER_DATA_L;
                    end
                end

                S_HEADER_DATA_L: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        data_size[7:0] <= rx_byte;
                        state <= S_HEADER_DATA_H;
                    end
                end

                S_HEADER_DATA_H: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        data_size[15:8] <= rx_byte;
                        wptr <= '0;
                        ptr  <= 24'd0;
                        left <= {rx_byte[5:0], data_size[7:0]};
                        addr_n <= 2'd0;
                        instr_waddr <= 8'd0;
                        byte_toggle <= 1'b0;
                        if (load_only) begin
                            state <= S_LOAD_ADDR;
                        end else if (instr_size == 0) begin
                            state <= S_LOAD_DATA;
                        end else begin
                            state <= S_LOAD_INSTR;
                        end
                    end
                end

                S_LOAD_ADDR: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        ptr    <= {rx_byte, ptr[23:8]};
                        addr_n <= addr_n + 2'd1;
                        if (addr_n == 2'd2) state <= (left == 0) ? S_HEADER_INSTR_L : S_LOAD_DATA;
                    end
                end

                // ============================================================
                // LOAD INSTR: assemble byte pairs (low then high) into 16-bit
                // instruction words. `instr_size` is the number of WORDS; one
                // word is written per high byte, so wptr counts words (not
                // bytes) and we only test for completion on the high byte —
                // which is always the last byte of a whole-word stream.
                // ============================================================
                S_LOAD_INSTR: begin
                    loading <= 1'b1;
                    if (rx_valid) begin
                        if (byte_toggle == 1'b0) begin
                            // Low byte: just latch it, wait for the high byte.
                            instr_wdata_reg[7:0] <= rx_byte;
                            byte_toggle <= 1'b1;
                        end else begin
                            // High byte: assemble the full word and write it at
                            // its word index. instr_waddr is driven straight from
                            // wptr (NOT a running increment) — the program_memory
                            // write is registered, so a same-cycle increment would
                            // land the word one slot too high (off-by-one).
                            instr_wdata <= {rx_byte, instr_wdata_reg[7:0]};
                            instr_we    <= 1'b1;
                            instr_waddr <= wptr[7:0];
                            byte_toggle <= 1'b0;

                            if (wptr == instr_size - 1) begin
                                wptr  <= '0;
                                state <= (data_size[13:0] == 0) ? S_RUN : S_LOAD_DATA;
                                if (data_size[13:0] == 0) gpu_start <= 1'b1;
                            end else begin
                                wptr <= wptr + 1'b1;
                            end
                        end
                    end
                end

                // ============================================================
                // LOAD DATA: Write incoming payload sequentially into SRAM
                // ============================================================
                S_LOAD_DATA: begin
                    loading <= 1'b1;
                    if (data_size[13:0] == 0) begin
                        gpu_start <= 1'b1;
                        loading <= 1'b0;
                        state <= S_RUN;
                    end else if (rx_valid) begin
                        // bit 15 of data_size sends the payload to global
                        // memory (SDRAM, shared by all cores) instead of
                        // the cores' data memories
                        mem_we    <= !data_size[15];
                        g_we      <= data_size[15];
                        waddr_r   <= ptr[22:0];
                        mem_wdata <= rx_byte;
                        ptr       <= ptr + 24'd1;
                        left      <= left - 14'd1;

                        if (left == 14'd1) begin
                            // Last byte of the payload just landed.
                            if (load_only)
                                state     <= S_HEADER_INSTR_L;   // on to the next frame
                            else begin
                                gpu_start <= 1'b1;       // wake the GPU
                                loading   <= 1'b0;       // release the write port
                                state     <= S_RUN;
                            end
                        end
                    end
                end

                // ============================================================
                // RUNNING: GPU reads the loaded data; DMA is idle.
                // ============================================================
                S_RUN: begin
                    loading <= 1'b0;
                    if (gpu_done && !gpu_done_d) state <= S_HEADER_INSTR_L;
                end

                default: state <= S_HEADER_INSTR_L;
            endcase
        end
    end
endmodule
