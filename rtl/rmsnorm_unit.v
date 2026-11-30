`timescale 1ns/1ps
module rmsnorm_unit #(
    parameter DIM      = 64,
    parameter LOG2DIM  = 6,
    parameter XW       = 24,
    parameter EPS      = 168,
    parameter RSQ_FILE = "C:/work/llm-fpga/rtl/mem/rsq_lut.mem"
)(
    input  wire                  clk,
    input  wire                  rst,
    // load the input vector x (Q12)
    input  wire                  x_we,
    input  wire [7:0]            x_addr,
    input  wire signed [XW-1:0]  x_data,
    input  wire                  start,
    output reg                   busy,
    // weight ROM (Q12): registered read, 1 cycle latency
    output wire [7:0]            w_addr,
    input  wire signed [31:0]    w_in,
    // result stream (one element per cycle)
    output reg                   o_we,
    output reg  [7:0]            o_addr,
    output reg  signed [31:0]    o_data,
    output reg                   done
);
    localparam S_IDLE = 2'd0, S_SQ = 2'd1, S_RS = 2'd2, S_OUT = 2'd3;

    reg [1:0] state;
    reg [7:0] cnt;
    reg [3:0] k;

    // ---- x memory (registered read) ----
    reg signed [XW-1:0] xmem [0:DIM-1];
    always @(posedge clk) if (x_we) xmem[x_addr] <= x_data;
    wire [7:0] xa = (cnt < DIM) ? cnt : 8'd0;
    reg signed [XW-1:0] xr;
    always @(posedge clk) xr <= xmem[xa];

    // ---- sum of squares ----
    reg f1, f2;
    reg signed [47:0] sq;
    reg signed [55:0] sum;
    wire issue_sq = (state == S_SQ) && (cnt < DIM);
    always @(posedge clk) begin
        if (rst) begin
            f1 <= 1'b0; f2 <= 1'b0; sq <= 48'sd0; sum <= 56'sd0;
        end else begin
            f1 <= issue_sq;
            f2 <= f1;
            sq <= xr * xr;
            if (state == S_IDLE) sum <= 56'sd0;
            else if (f2)         sum <= sum + sq;
        end
    end

    // ---- 1/sqrt in Q16 (same math as Python rsqrt_q16) ----
    reg [31:0] rsq_rom [0:1023];
    initial $readmemh(RSQ_FILE, rsq_rom);

    function [5:0] bitlen56;
        input [55:0] v;
        integer i;
        begin
            bitlen56 = 6'd0;
            for (i = 0; i < 56; i = i + 1)
                if (v[i]) bitlen56 = i + 1;
        end
    endfunction

    reg [55:0]        ss_r;
    reg [5:0]         bl_r, n_r;
    reg signed [6:0]  sh_r, e_r;
    reg [9:0]         t_r;
    reg [31:0]        lut_r, base_r;
    reg signed [31:0] r_q;

    // ---- output pipeline: y = (x*r)>>16 ; out = (y*w)>>12 ----
    reg signed [55:0] p1;
    reg signed [31:0] y_r, wd1, wd2;
    reg signed [63:0] p2;
    reg ov1, ov2, ov3, ov4;
    reg [7:0] oa1, oa2, oa3, oa4;
    wire issue_o = (state == S_OUT) && (cnt < DIM);
    assign w_addr = cnt;

    always @(posedge clk) begin
        if (rst) begin
            ov1 <= 1'b0; ov2 <= 1'b0; ov3 <= 1'b0; ov4 <= 1'b0; o_we <= 1'b0;
            oa1 <= 8'd0; oa2 <= 8'd0; oa3 <= 8'd0; oa4 <= 8'd0; o_addr <= 8'd0;
            o_data <= 32'sd0;
        end else begin
            p1     <= xr * r_q;
            wd1    <= w_in;
            y_r    <= p1 >>> 16;
            wd2    <= wd1;
            p2     <= y_r * wd2;
            o_data <= p2 >>> 12;
            ov1 <= issue_o; ov2 <= ov1; ov3 <= ov2; ov4 <= ov3; o_we <= ov4;
            oa1 <= cnt; oa2 <= oa1; oa3 <= oa2; oa4 <= oa3; o_addr <= oa4;
        end
    end

    // ---- control ----
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; cnt <= 8'd0; k <= 4'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; cnt <= 8'd0; state <= S_SQ;
                end
                S_SQ: begin
                    if (cnt == DIM + 2) begin state <= S_RS; k <= 4'd0; end
                    else cnt <= cnt + 1;
                end
                S_RS: begin
                    case (k)
                        4'd0: ss_r <= (sum >> LOG2DIM) + EPS;
                        4'd1: bl_r <= bitlen56(ss_r);
                        4'd2: n_r  <= bl_r[0] ? (bl_r + 6'd1) : bl_r;
                        4'd3: sh_r <= $signed({1'b0, n_r}) - 7'sd10;
                        4'd4: t_r  <= (sh_r >= 0) ? (ss_r >> sh_r) : (ss_r << (-sh_r));
                        4'd5: lut_r <= rsq_rom[t_r];
                        4'd6: begin
                            base_r <= lut_r << 12;
                            e_r    <= sh_r >>> 1;
                        end
                        4'd7: begin
                            r_q   <= (e_r >= 0) ? (base_r >> e_r) : (base_r << (-e_r));
                            cnt   <= 8'd0;
                            state <= S_OUT;
                        end
                        default: ;
                    endcase
                    if (k != 4'd7) k <= k + 4'd1;
                end
                S_OUT: begin
                    if (cnt == DIM + 4) begin
                        done <= 1'b1; busy <= 1'b0; state <= S_IDLE;
                    end else cnt <= cnt + 1;
                end
            endcase
        end
    end
endmodule