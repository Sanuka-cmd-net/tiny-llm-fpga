`timescale 1ns/1ps
module rope_unit #(
    parameter VW       = 24,
    parameter VMAX     = 64,
    parameter LOG2HSH  = 2,     // log2(head_size/2); head_size = 8
    parameter COS_FILE = "C:/work/llm-fpga/rtl/mem/rope_cos.mem",
    parameter SIN_FILE = "C:/work/llm-fpga/rtl/mem/rope_sin.mem"
)(
    input  wire                  clk,
    input  wire                  rst,
    // load the vector (Q12), even/odd elements are the pairs
    input  wire                  v_we,
    input  wire [7:0]            v_addr,
    input  wire signed [VW-1:0]  v_data,
    input  wire                  start,
    input  wire [7:0]            npairs,
    input  wire [8:0]            pos,
    output reg                   busy,
    // result stream: one pair per cycle
    output reg                   o_we,
    output reg  [7:0]            o_pair,
    output reg  signed [31:0]    o_d0,
    output reg  signed [31:0]    o_d1,
    output reg                   done
);
    localparam S_IDLE = 1'b0, S_RUN = 1'b1;

    reg       state;
    reg [7:0] cnt;

    // ---- vector memory (even / odd elements in separate memories) ----
    reg signed [VW-1:0] vm0 [0:VMAX/2-1];
    reg signed [VW-1:0] vm1 [0:VMAX/2-1];
    always @(posedge clk) begin
        if (v_we) begin
            if (v_addr[0]) vm1[v_addr[7:1]] <= v_data;
            else           vm0[v_addr[7:1]] <= v_data;
        end
    end

    // ---- cos / sin ROMs (Q14) ----
    reg signed [15:0] cos_rom [0:2047];
    reg signed [15:0] sin_rom [0:2047];
    initial begin
        $readmemh(COS_FILE, cos_rom);
        $readmemh(SIN_FILE, sin_rom);
    end

    wire issue = (state == S_RUN) && (cnt < npairs);
    wire [7:0] pa = (cnt < npairs) ? cnt : 8'd0;

    // ---- 3-stage pipeline ----
    reg signed [VW-1:0]   a0, a1;
    reg signed [15:0]     cs, sn;
    reg signed [VW+15:0]  m00, m11, m01, m10;
    reg ov1, ov2;
    reg [7:0] op1, op2;

    always @(posedge clk) begin
        a0  <= vm0[pa];
        a1  <= vm1[pa];
        cs  <= cos_rom[{pos, pa[LOG2HSH-1:0]}];
        sn  <= sin_rom[{pos, pa[LOG2HSH-1:0]}];
        m00 <= a0 * cs;
        m11 <= a1 * sn;
        m01 <= a0 * sn;
        m10 <= a1 * cs;
        o_d0 <= (m00 - m11) >>> 14;
        o_d1 <= (m01 + m10) >>> 14;
    end

    always @(posedge clk) begin
        if (rst) begin
            ov1 <= 1'b0; ov2 <= 1'b0; o_we <= 1'b0;
            op1 <= 8'd0; op2 <= 8'd0; o_pair <= 8'd0;
        end else begin
            ov1 <= issue; ov2 <= ov1; o_we <= ov2;
            op1 <= cnt;   op2 <= op1; o_pair <= op2;
        end
    end

    // ---- control ----
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; cnt <= 8'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; cnt <= 8'd0; state <= S_RUN;
                end
                S_RUN: begin
                    if (cnt == npairs + 2) begin
                        done <= 1'b1; busy <= 1'b0; state <= S_IDLE;
                    end else cnt <= cnt + 1;
                end
            endcase
        end
    end
endmodule