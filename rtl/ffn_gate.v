`timescale 1ns/1ps
module ffn_gate #(
    parameter QW       = 24,
    parameter N        = 172,
    parameter SIG_FILE = "C:/work/llm-fpga/rtl/mem/sig_lut.mem"
)(
    input  wire                  clk,
    input  wire                  rst,
    // load vectors (Q12): sel 0 = h1, sel 1 = h3
    input  wire                  in_we,
    input  wire                  in_sel,
    input  wire [7:0]            in_addr,
    input  wire signed [QW-1:0]  in_data,
    input  wire                  start,
    output reg                   busy,
    // result stream: N elements of g
    output reg                   o_we,
    output reg  [7:0]            o_addr,
    output reg  signed [31:0]    o_data,
    output reg                   done
);
    localparam S_IDLE = 1'b0, S_ISSUE = 1'b1;

    reg        state;
    reg [7:0]  cnt;

    // ---- input buffers ----
    reg signed [QW-1:0] h1m [0:255];
    reg signed [QW-1:0] h3m [0:255];
    always @(posedge clk) begin
        if (in_we && !in_sel) h1m[in_addr] <= in_data;
        if (in_we &&  in_sel) h3m[in_addr] <= in_data;
    end

    // ---- sigmoid ROM ----
    reg [31:0] sig_rom [0:1023];
    initial $readmemh(SIG_FILE, sig_rom);

    wire issue = (state == S_ISSUE);

    // stage 1: buffer read
    reg signed [QW-1:0] h1a, h3a;
    reg                 va;
    reg [7:0]           aa;
    // stage 2: index
    reg [9:0]           idx_r;
    reg signed [QW-1:0] h1b, h3b;
    reg                 vb;
    reg [7:0]           ab;
    // stage 3: ROM read
    reg [16:0]          sig_r;
    reg signed [QW-1:0] h1c, h3c;
    reg                 vc;
    reg [7:0]           ac;
    // stage 4: h1 * sig
    reg signed [QW+16:0] mul1;
    reg signed [QW-1:0]  h3d;
    reg                  vd;
    reg [7:0]            ad;
    // stage 5: silu
    reg signed [QW-1:0]  silu_r, h3e;
    reg                  ve;
    reg [7:0]            ae;
    // stage 6: silu * h3
    reg signed [2*QW-1:0] mul2;
    reg                   vf;
    reg [7:0]             af;

    wire signed [QW+1:0] t  = h1a + 32800;     // 8*4096 + 32
    wire signed [QW+1:0] t6 = t >>> 6;

    always @(posedge clk) begin
        if (rst) begin
            va <= 1'b0; vb <= 1'b0; vc <= 1'b0; vd <= 1'b0; ve <= 1'b0; vf <= 1'b0;
            o_we <= 1'b0;
        end else begin
            va <= issue;  vb <= va;  vc <= vb;  vd <= vc;  ve <= vd;  vf <= ve;
            o_we <= vf;
        end
        // stage 1
        h1a <= h1m[cnt];
        h3a <= h3m[cnt];
        aa  <= cnt;
        // stage 2
        if (t6 < 0)          idx_r <= 10'd0;
        else if (t6 > 1023)  idx_r <= 10'd1023;
        else                 idx_r <= t6[9:0];
        h1b <= h1a; h3b <= h3a; ab <= aa;
        // stage 3
        sig_r <= sig_rom[idx_r][16:0];
        h1c <= h1b; h3c <= h3b; ac <= ab;
        // stage 4
        mul1 <= h1c * $signed({1'b0, sig_r});
        h3d  <= h3c; ad <= ac;
        // stage 5
        silu_r <= mul1 >>> 16;
        h3e    <= h3d; ae <= ad;
        // stage 6
        mul2 <= silu_r * h3e;
        af   <= ae;
        // stage 7: output
        o_data <= mul2 >>> 12;
        o_addr <= af;
    end

    // ---- control ----
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; cnt <= 8'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; cnt <= 8'd0; state <= S_ISSUE;
                end
                S_ISSUE: begin
                    if (cnt == N - 1) state <= S_IDLE;
                    else cnt <= cnt + 1;
                end
            endcase
            if (vf && af == N - 1) begin
                done <= 1'b1; busy <= 1'b0;
            end
        end
    end
endmodule