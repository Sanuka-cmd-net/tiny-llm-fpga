`timescale 1ns/1ps
module llm_top (
    input  wire         clk,
    input  wire         rst,
    input  wire [8:0]   token_in,
    input  wire [8:0]   pos,
    input  wire         start,
    output reg          busy,
    output reg  [8:0]   token_out,
    output reg          done
);
    localparam T_IDLE = 4'd0, T_DLY = 4'd1, T_EMB = 4'd2, T_A_GO = 4'd3, T_A_W = 4'd4,
               T_F_GO = 4'd5, T_F_W = 4'd6, T_NXT = 4'd7, T_H_GO = 4'd8, T_H_W = 4'd9;

    reg [3:0] state, nxt;
    reg [3:0] wcnt;
    reg [6:0] cnt;
    reg [2:0] layer_t;
    reg [8:0] token_r, pos_r;
    reg       a_start, f_start, h_start;

    // ---- embedding table (computed in Python, bit-exact) ----
    reg [31:0] emb_rom [0:32767];
    initial $readmemh("C:/work/llm-fpga/rtl/mem/emb_x.mem", emb_rom);
    reg               emb_we;
    reg [7:0]         emb_addr;
    reg signed [23:0] emb_data;

    wire is_last = (layer_t == 3'd4);

    // ---- attention half ----
    wire               a_done, a_o_we;
    wire [7:0]         a_o_addr;
    wire signed [23:0] a_o_data;
    wire               f_done, f_o_we;
    wire [7:0]         f_o_addr;
    wire signed [23:0] f_o_data;

    wire               a_ld_we   = emb_we | (f_o_we & ~is_last);
    wire [7:0]         a_ld_addr = emb_we ? emb_addr : f_o_addr;
    wire signed [23:0] a_ld_data = emb_we ? emb_data : f_o_data;

    attn_half ua (
        .clk(clk), .rst(rst), .layer(layer_t), .pos(pos_r),
        .ld_we(a_ld_we), .ld_addr(a_ld_addr), .ld_data(a_ld_data),
        .start(a_start), .busy(),
        .o_we(a_o_we), .o_addr(a_o_addr), .o_data(a_o_data), .done(a_done));

    // ---- FFN half (input = attention output) ----
    ffn_half uf (
        .clk(clk), .rst(rst), .layer(layer_t),
        .ld_we(a_o_we), .ld_addr(a_o_addr), .ld_data(a_o_data),
        .start(f_start), .busy(),
        .o_we(f_o_we), .o_addr(f_o_addr), .o_data(f_o_data), .done(f_done));

    // ---- head: final rmsnorm + wcls + argmax ----
    wire [8:0] h_tok;
    wire       h_done;
    head_unit uh (
        .clk(clk), .rst(rst),
        .ld_we(f_o_we & is_last), .ld_addr(f_o_addr), .ld_data(f_o_data),
        .start(h_start), .busy(),
        .tok(h_tok), .done(h_done));

    // ---- controller ----
    always @(posedge clk) begin
        if (rst) begin
            state <= T_IDLE; nxt <= T_IDLE; wcnt <= 4'd0; cnt <= 7'd0;
            layer_t <= 3'd0; token_r <= 9'd0; pos_r <= 9'd0;
            busy <= 1'b0; done <= 1'b0; token_out <= 9'd0;
            a_start <= 1'b0; f_start <= 1'b0; h_start <= 1'b0; emb_we <= 1'b0;
        end else begin
            a_start <= 1'b0; f_start <= 1'b0; h_start <= 1'b0; emb_we <= 1'b0;
            done <= 1'b0;
            case (state)
                T_IDLE: if (start) begin
                    token_r <= token_in; pos_r <= pos; layer_t <= 3'd0;
                    busy <= 1'b1; cnt <= 7'd0; state <= T_EMB;
                end
                T_DLY: begin
                    if (wcnt == 4'd0) state <= nxt;
                    else wcnt <= wcnt - 1;
                end
                T_EMB: begin
                    emb_we   <= 1'b1;
                    emb_addr <= {1'b0, cnt};
                    emb_data <= emb_rom[{token_r, 6'b000000} + cnt][23:0];
                    if (cnt == 7'd63) begin wcnt <= 4'd3; nxt <= T_A_GO; state <= T_DLY; end
                    else cnt <= cnt + 1;
                end
                T_A_GO: begin a_start <= 1'b1; state <= T_A_W; end
                T_A_W:  if (a_done) begin wcnt <= 4'd3; nxt <= T_F_GO; state <= T_DLY; end
                T_F_GO: begin f_start <= 1'b1; state <= T_F_W; end
                T_F_W:  if (f_done) begin wcnt <= 4'd3; nxt <= T_NXT; state <= T_DLY; end
                T_NXT: begin
                    if (is_last) state <= T_H_GO;
                    else begin layer_t <= layer_t + 1; state <= T_A_GO; end
                end
                T_H_GO: begin h_start <= 1'b1; state <= T_H_W; end
                T_H_W:  if (h_done) begin
                    token_out <= h_tok; done <= 1'b1; busy <= 1'b0; state <= T_IDLE;
                end
                default: state <= T_IDLE;
            endcase
        end
    end
endmodule