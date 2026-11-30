`timescale 1ns/1ps
module ffn_half (
    input  wire                 clk,
    input  wire                 rst,
    input  wire [2:0]           layer,
    // load x (Q12) before start
    input  wire                 ld_we,
    input  wire [7:0]           ld_addr,
    input  wire signed [23:0]   ld_data,
    input  wire                 start,
    output reg                  busy,
    // result: x after the FFN, streamed (64 elements)
    output wire                 o_we,
    output wire [7:0]           o_addr,
    output wire signed [23:0]   o_data,
    output reg                  done
);
    // ---------------- states ----------------
    localparam S_IDLE   = 5'd0,  S_DLY    = 5'd1,  S_RES_GO = 5'd2,  S_RES_W  = 5'd3,
               S_RMS_GO = 5'd4,  S_RMS_W  = 5'd5,  S_L_CLR  = 5'd6,  S_L_LOAD = 5'd7,
               S_L_GO   = 5'd8,  S_L_W    = 5'd9,  S_L_NXT  = 5'd10, S_G_CLR  = 5'd11,
               S_G_GO   = 5'd12, S_G_W    = 5'd13, S_ADD    = 5'd14, S_OUT_GO = 5'd15,
               S_OUT_W  = 5'd16;

    reg [4:0]  state, nxt;
    reg [3:0]  wcnt;
    reg [7:0]  cnt;
    reg [1:0]  pj;          // linear pass: 0 w1, 1 w3, 2 w2
    reg        fin, lsrc;
    reg [2:0]  layer_r;

    // pulses
    reg res_start, rms_start, l_clr, l_start, g_start, add_go;
    // replay of xb into linear
    reg               lr_we;
    reg [7:0]         lr_addr;
    reg signed [23:0] lr_data;

    // buffers
    reg signed [23:0] xb_buf [0:63];
    reg [64*32-1:0]   yflat;

    // ---------------- residual_add ----------------
    wire               res_o_we, res_done;
    wire [7:0]         res_o_addr;
    wire signed [23:0] res_o_data;
    residual_add #(.N(64), .XW(24)) res (
        .clk(clk), .rst(rst),
        .ld_we(ld_we), .ld_addr(ld_addr), .ld_data(ld_data),
        .add_valid(add_go), .add_vec(yflat),
        .start(res_start), .busy(),
        .o_we(res_o_we), .o_addr(res_o_addr), .o_data(res_o_data), .done(res_done));

    wire r2m = res_o_we & ~fin;
    assign o_we   = res_o_we & fin;
    assign o_addr = res_o_addr;
    assign o_data = res_o_data;

    // ---------------- rmsnorm (ffn weights) ----------------
    wire [7:0]          rms_w_addr;
    reg  signed [31:0]  rms_w_in;
    wire                rms_o_we, rms_done;
    wire [7:0]          rms_o_addr;
    wire signed [31:0]  rms_o_data;
    reg [31:0] rms_rom [0:319];
    initial $readmemh("C:/work/llm-fpga/rtl/mem/rms_ffn.mem", rms_rom);
    always @(posedge clk) rms_w_in <= rms_rom[layer_r * 64 + rms_w_addr];

    rmsnorm_unit rms (
        .clk(clk), .rst(rst),
        .x_we(r2m), .x_addr(res_o_addr), .x_data(res_o_data),
        .start(rms_start), .busy(),
        .w_addr(rms_w_addr), .w_in(rms_w_in),
        .o_we(rms_o_we), .o_addr(rms_o_addr), .o_data(rms_o_data), .done(rms_done));

    // ---------------- linear ----------------
    wire               g_o_we, g_done;
    wire [7:0]         g_o_addr;
    wire signed [31:0] g_o_data;

    wire               lin_in_we   = lsrc ? g_o_we : lr_we;
    wire [7:0]         lin_in_addr = lsrc ? g_o_addr : lr_addr;
    wire signed [23:0] lin_in_data = lsrc ? g_o_data[23:0] : lr_data;
    wire [2:0]         l_sel  = 3'd4 + {1'b0, pj};            // 4 w1, 5 w3, 6 w2
    wire [9:0]         l_rows = (pj == 2'd2) ? 10'd64  : 10'd172;
    wire [9:0]         l_cols = (pj == 2'd2) ? 10'd172 : 10'd64;

    wire               lin_o_we, lin_done;
    wire [9:0]         lin_o_addr;
    wire signed [31:0] lin_o_data;
    linear_unit #(.XW(24)) lin (
        .clk(clk), .rst(rst), .sel(l_sel), .layer(layer_r),
        .rows(l_rows), .cols(l_cols),
        .in_clr(l_clr), .in_we(lin_in_we), .in_addr(lin_in_addr), .in_data(lin_in_data),
        .start(l_start), .busy(),
        .o_we(lin_o_we), .o_addr(lin_o_addr), .o_data(lin_o_data), .done(lin_done));

    // ---------------- ffn_gate (h1, h3 come straight from linear) ----------------
    wire g_in_we  = lin_o_we & ~pj[1];
    wire g_in_sel = pj[0];
    ffn_gate #(.QW(24)) fg (
        .clk(clk), .rst(rst),
        .in_we(g_in_we), .in_sel(g_in_sel), .in_addr(lin_o_addr[7:0]),
        .in_data(lin_o_data[23:0]),
        .start(g_start), .busy(),
        .o_we(g_o_we), .o_addr(g_o_addr), .o_data(g_o_data), .done(g_done));

    // ---------------- capture streams into buffers ----------------
    always @(posedge clk) begin
        if (rms_o_we) xb_buf[rms_o_addr[5:0]] <= rms_o_data[23:0];
        if (lin_o_we && pj == 2'd2) yflat[lin_o_addr[5:0]*32 +: 32] <= lin_o_data;
    end

    // ---------------- controller ----------------
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; nxt <= S_IDLE; wcnt <= 4'd0; cnt <= 8'd0;
            pj <= 2'd0; fin <= 1'b0; lsrc <= 1'b0;
            layer_r <= 3'd0; busy <= 1'b0; done <= 1'b0;
            res_start <= 1'b0; rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0;
            g_start <= 1'b0; add_go <= 1'b0; lr_we <= 1'b0;
        end else begin
            res_start <= 1'b0; rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0;
            g_start <= 1'b0; add_go <= 1'b0; lr_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    layer_r <= layer; busy <= 1'b1;
                    fin <= 1'b0; lsrc <= 1'b0; pj <= 2'd0;
                    state <= S_RES_GO;
                end
                S_DLY: begin
                    if (wcnt == 4'd0) state <= nxt;
                    else wcnt <= wcnt - 1;
                end
                // x -> rmsnorm
                S_RES_GO: begin res_start <= 1'b1; state <= S_RES_W; end
                S_RES_W:  if (res_done) begin wcnt <= 4'd3; nxt <= S_RMS_GO; state <= S_DLY; end
                S_RMS_GO: begin rms_start <= 1'b1; state <= S_RMS_W; end
                S_RMS_W:  if (rms_done) begin
                    wcnt <= 4'd3; nxt <= S_L_CLR; state <= S_DLY;
                end
                // linear pass (w1, w3 from xb_buf)
                S_L_CLR: begin l_clr <= 1'b1; cnt <= 8'd0; state <= S_L_LOAD; end
                S_L_LOAD: begin
                    lr_we <= 1'b1; lr_addr <= cnt; lr_data <= xb_buf[cnt[5:0]];
                    if (cnt == 8'd63) begin wcnt <= 4'd3; nxt <= S_L_GO; state <= S_DLY; end
                    else cnt <= cnt + 1;
                end
                S_L_GO: begin l_start <= 1'b1; state <= S_L_W; end
                S_L_W:  if (lin_done) begin wcnt <= 4'd3; nxt <= S_L_NXT; state <= S_DLY; end
                S_L_NXT: begin
                    case (pj)
                        2'd0: begin pj <= 2'd1; state <= S_L_CLR; end
                        2'd1: state <= S_G_CLR;
                        default: state <= S_ADD;
                    endcase
                end
                // gate: its output streams straight into linear (w2)
                S_G_CLR: begin pj <= 2'd2; lsrc <= 1'b1; l_clr <= 1'b1; state <= S_G_GO; end
                S_G_GO:  begin g_start <= 1'b1; state <= S_G_W; end
                S_G_W:   if (g_done) begin wcnt <= 4'd3; nxt <= S_L_GO; state <= S_DLY; end
                // x = x + w2(g)
                S_ADD: begin add_go <= 1'b1; wcnt <= 4'd3; nxt <= S_OUT_GO; state <= S_DLY; end
                S_OUT_GO: begin fin <= 1'b1; res_start <= 1'b1; state <= S_OUT_W; end
                S_OUT_W:  if (res_done) begin
                    done <= 1'b1; busy <= 1'b0; state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule