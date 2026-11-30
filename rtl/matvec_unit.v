`timescale 1ns/1ps
module matvec_unit #(
    parameter P        = 64,
    parameter COLS_MAX = 172,
    parameter XW       = 24,
    parameter MW       = 18,
    parameter R        = 20
)(
    input  wire                  clk,
    input  wire                  rst,
    // x vector load (Q12). Pulse x_clr once before writing a new vector.
    input  wire                  x_clr,
    input  wire                  x_we,
    input  wire [7:0]            x_addr,
    input  wire signed [XW-1:0]  x_data,
    // job. start must come at least 2 cycles after the last x_we.
    input  wire                  start,
    input  wire [9:0]            rows,
    input  wire [9:0]            cols,
    output reg                   busy,
    // weight memory: read latency must be exactly 3 cycles
    output wire [9:0]            w_blk,
    output wire [9:0]            w_col,
    input  wire [P*8-1:0]        w_data,
    // scale multipliers of the current block (combinational read)
    output wire [9:0]            m_blk,
    input  wire [P*MW-1:0]       m_data,
    // results: P outputs per row block
    output reg                   y_valid,
    output reg  [9:0]            y_blk,
    output reg  [P*32-1:0]       y_data,
    output reg                   done
);
    localparam S_IDLE = 2'd0, S_SHIFT = 2'd1, S_MAC = 2'd2, S_REQ = 2'd3;
    localparam DRAIN  = 4;

    reg [1:0]  state;
    reg [9:0]  cnt, blk, nblk;
    reg [4:0]  s;
    reg [5:0]  sh_r;

    // ---------------- x register file + running max|x| ----------------
    reg signed [XW-1:0] xmem [0:COLS_MAX-1];
    always @(posedge clk) if (x_we) xmem[x_addr] <= x_data;

    reg          xw_v;
    reg [XW-1:0] xw_abs;
    reg [XW-1:0] maxabs;
    always @(posedge clk) begin
        if (rst) begin
            xw_v <= 1'b0; xw_abs <= {XW{1'b0}}; maxabs <= {XW{1'b0}};
        end else begin
            xw_v   <= x_we;
            xw_abs <= x_data[XW-1] ? (~x_data + 1'b1) : x_data;
            if (x_clr)                           maxabs <= {XW{1'b0}};
            else if (xw_v && (xw_abs > maxabs))  maxabs <= xw_abs;
        end
    end

    function [4:0] bitlen;
        input [XW-1:0] v;
        integer i;
        begin
            bitlen = 5'd0;
            for (i = 0; i < XW; i = i + 1)
                if (v[i]) bitlen = i + 1;
        end
    endfunction

    wire [4:0] bl    = bitlen(maxabs);
    wire [4:0] s_new = (bl > 5'd7) ? (bl - 5'd7) : 5'd0;

    // ---------------- x quantizer: 3 pipeline stages ----------------
    wire [7:0] xa = (cnt < cols) ? cnt[7:0] : 8'd0;
    wire signed [XW-1:0] xv = xmem[xa];
    reg  signed [XW-1:0] xv_r, xs_r;
    reg  signed [7:0]    xq_d;

    wire signed [XW-1:0] rnd_c = (s == 5'd0) ? {XW{1'b0}}
                                 : ({{(XW-1){1'b0}}, 1'b1} << (s - 1));
    wire signed [XW-1:0] x_sum = xv_r + rnd_c;
    wire signed [XW-1:0] x_sh  = x_sum >>> s;
    wire signed [XW-1:0] x_sel = (s == 5'd0) ? xv_r : x_sh;

    always @(posedge clk) begin
        xv_r <= xv;
        xs_r <= x_sel;
        xq_d <= (xs_r > 127) ? 8'sd127 : (xs_r < -127) ? -8'sd127 : xs_r[7:0];
    end

    // ---------------- valid pipeline (issue -> accumulate) ----------------
    wire issue_v = (state == S_MAC) && (cnt < cols);
    reg iv1, iv2, iv3, iv4, iv5;
    always @(posedge clk) begin
        if (rst) begin
            iv1 <= 1'b0; iv2 <= 1'b0; iv3 <= 1'b0; iv4 <= 1'b0; iv5 <= 1'b0;
        end else begin
            iv1 <= issue_v; iv2 <= iv1; iv3 <= iv2; iv4 <= iv3; iv5 <= iv4;
        end
    end

    // ---------------- P parallel lanes ----------------
    wire clear_acc = (state == S_SHIFT) | (state == S_REQ);
    wire [P*32-1:0] y_comb;

    genvar gi;
    generate
        for (gi = 0; gi < P; gi = gi + 1) begin : lane
            wire signed [7:0]    wv = w_data[gi*8 +: 8];
            wire signed [MW-1:0] mv = m_data[gi*MW +: MW];
            reg  signed [7:0]    a_r, b_r;
            reg  signed [15:0]   m_r;
            (* use_dsp = "yes" *) reg signed [23:0] acc;
            reg  signed [MW+23:0] prod_r;
            always @(posedge clk) begin
                a_r <= wv;
                b_r <= xq_d;
                m_r <= a_r * b_r;
                if (clear_acc)  acc <= 24'sd0;
                else if (iv5)   acc <= acc + m_r;
                prod_r <= acc * mv;
            end
            wire signed [MW+23:0] rnd = {{(MW+23){1'b0}}, 1'b1} << (sh_r - 1);
            wire signed [MW+23:0] res = (prod_r + rnd) >>> sh_r;
            assign y_comb[gi*32 +: 32] = res[31:0];
        end
    endgenerate

    // ---------------- control ----------------
    reg       req_d, last_d;
    reg [9:0] blk_d;

    assign w_blk = blk;
    assign w_col = cnt;
    assign m_blk = blk;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; cnt <= 10'd0; blk <= 10'd0; nblk <= 10'd0;
            s <= 5'd0; sh_r <= 6'd0; req_d <= 1'b0; last_d <= 1'b0; blk_d <= 10'd0;
            y_valid <= 1'b0; y_blk <= 10'd0; y_data <= {(P*32){1'b0}}; done <= 1'b0;
        end else begin
            req_d   <= (state == S_REQ);
            last_d  <= (state == S_REQ) && (blk == nblk - 1);
            blk_d   <= blk;
            y_valid <= req_d;
            done    <= req_d & last_d;
            if (req_d) begin
                y_data <= y_comb;
                y_blk  <= blk_d;
            end
            if (req_d & last_d) busy <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy  <= 1'b1;
                    blk   <= 10'd0;
                    nblk  <= (rows + P - 1) / P;
                    state <= S_SHIFT;
                end
                S_SHIFT: begin
                    s     <= s_new;
                    sh_r  <= R - s_new;
                    cnt   <= 10'd0;
                    state <= S_MAC;
                end
                S_MAC: begin
                    if (cnt == cols + DRAIN) state <= S_REQ;
                    else cnt <= cnt + 1;
                end
                S_REQ: begin
                    if (blk == nblk - 1) state <= S_IDLE;
                    else begin
                        blk <= blk + 1; cnt <= 10'd0; state <= S_MAC;
                    end
                end
            endcase
        end
    end
endmodule