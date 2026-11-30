`timescale 1ns/1ps
module attn_half (
    input  wire                 clk,
    input  wire                 rst,
    input  wire [2:0]           layer,
    input  wire [8:0]           pos,
    // load x (Q12) before start
    input  wire                 ld_we,
    input  wire [7:0]           ld_addr,
    input  wire signed [23:0]   ld_data,
    input  wire                 start,
    output reg                  busy,
    // result: x after attention, streamed (64 elements)
    output wire                 o_we,
    output wire [7:0]           o_addr,
    output wire signed [23:0]   o_data,
    output reg                  done
);
    // ---------------- states ----------------
    localparam S_IDLE   = 5'd0,  S_DLY    = 5'd1,  S_RES_GO = 5'd2,  S_RES_W  = 5'd3,
               S_RMS_GO = 5'd4,  S_RMS_W  = 5'd5,  S_L_CLR  = 5'd6,  S_L_LOAD = 5'd7,
               S_L_GO   = 5'd8,  S_L_W    = 5'd9,  S_L_NXT  = 5'd10, S_R_LOAD = 5'd11,
               S_R_GO   = 5'd12, S_R_W    = 5'd13, S_R_NXT  = 5'd14, S_A_LOAD = 5'd15,
               S_A_CLR  = 5'd16, S_A_GO   = 5'd17, S_A_W    = 5'd18, S_ADD    = 5'd19,
               S_OUT_GO = 5'd20, S_OUT_W  = 5'd21;

    reg [4:0]  state, nxt;
    reg [3:0]  wcnt;
    reg [7:0]  cnt;
    reg [1:0]  pj;          // linear pass: 0 wq, 1 wk, 2 wv, 3 wo
    reg        rj;          // rope pass: 0 q, 1 k
    reg        fin, lsrc;
    reg [2:0]  layer_r;
    reg [8:0]  pos_r;

    // pulses
    reg res_start, rms_start, l_clr, l_start, rp_start, au_start, add_go;
    // replay into linear
    reg               lr_we;
    reg [7:0]         lr_addr;
    reg signed [23:0] lr_data;
    // load into rope
    reg               rp_we;
    reg [7:0]         rp_addr;
    reg signed [23:0] rp_data;
    // load into attn_unit
    reg               au_we;
    reg [1:0]         au_sel;
    reg [5:0]         au_addr;
    reg signed [23:0] au_data;

    // buffers
    reg signed [23:0] xb_buf [0:63];
    reg signed [31:0] q_buf  [0:63];
    reg signed [31:0] k_buf  [0:31];
    reg signed [31:0] v_buf  [0:31];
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

    // ---------------- rmsnorm (att weights) ----------------
    wire [7:0]          rms_w_addr;
    reg  signed [31:0]  rms_w_in;
    wire                rms_o_we, rms_done;
    wire [7:0]          rms_o_addr;
    wire signed [31:0]  rms_o_data;
    reg [31:0] rms_rom [0:319];
    initial $readmemh("C:/work/llm-fpga/rtl/mem/rms_att.mem", rms_rom);
    always @(posedge clk) rms_w_in <= rms_rom[layer_r * 64 + rms_w_addr];

    rmsnorm_unit rms (
        .clk(clk), .rst(rst),
        .x_we(r2m), .x_addr(res_o_addr), .x_data(res_o_data),
        .start(rms_start), .busy(),
        .w_addr(rms_w_addr), .w_in(rms_w_in),
        .o_we(rms_o_we), .o_addr(rms_o_addr), .o_data(rms_o_data), .done(rms_done));

    // ---------------- linear ----------------
    wire               au_o_we, au_done;
    wire [5:0]         au_o_addr;
    wire signed [31:0] au_o_data;

    wire               lin_in_we   = lsrc ? au_o_we : lr_we;
    wire [7:0]         lin_in_addr = lsrc ? {2'b00, au_o_addr} : lr_addr;
    wire signed [23:0] lin_in_data = lsrc ? au_o_data[23:0] : lr_data;
    wire [2:0]         l_sel  = {1'b0, pj};
    wire [9:0]         l_rows = (pj == 2'd1 || pj == 2'd2) ? 10'd32 : 10'd64;

    wire               lin_o_we, lin_done;
    wire [9:0]         lin_o_addr;
    wire signed [31:0] lin_o_data;
    linear_unit #(.XW(24)) lin (
        .clk(clk), .rst(rst), .sel(l_sel), .layer(layer_r),
        .rows(l_rows), .cols(10'd64),
        .in_clr(l_clr), .in_we(lin_in_we), .in_addr(lin_in_addr), .in_data(lin_in_data),
        .start(l_start), .busy(),
        .o_we(lin_o_we), .o_addr(lin_o_addr), .o_data(lin_o_data), .done(lin_done));

    // ---------------- rope ----------------
    wire               rp_o_we, rp_done;
    wire [7:0]         rp_o_pair;
    wire signed [31:0] rp_o_d0, rp_o_d1;
    rope_unit rp (
        .clk(clk), .rst(rst),
        .v_we(rp_we), .v_addr(rp_addr), .v_data(rp_data),
        .start(rp_start), .npairs(rj ? 8'd16 : 8'd32), .pos(pos_r), .busy(),
        .o_we(rp_o_we), .o_pair(rp_o_pair), .o_d0(rp_o_d0), .o_d1(rp_o_d1), .done(rp_done));

    // ---------------- attn_unit ----------------
    attn_unit #(.QW(24)) au (
        .clk(clk), .rst(rst),
        .in_we(au_we), .in_sel(au_sel), .in_addr(au_addr), .in_data(au_data),
        .start(au_start), .layer(layer_r), .pos(pos_r), .busy(),
        .o_we(au_o_we), .o_addr(au_o_addr), .o_data(au_o_data), .done(au_done));

    // ---------------- capture streams into buffers ----------------
    always @(posedge clk) begin
        if (rms_o_we) xb_buf[rms_o_addr[5:0]] <= rms_o_data[23:0];
        if (lin_o_we) begin
            case (pj)
                2'd0: q_buf[lin_o_addr[5:0]] <= lin_o_data;
                2'd1: k_buf[lin_o_addr[4:0]] <= lin_o_data;
                2'd2: v_buf[lin_o_addr[4:0]] <= lin_o_data;
                2'd3: yflat[lin_o_addr[5:0]*32 +: 32] <= lin_o_data;
            endcase
        end
        if (rp_o_we) begin
            if (!rj) begin
                q_buf[{rp_o_pair[4:0], 1'b0}] <= rp_o_d0;
                q_buf[{rp_o_pair[4:0], 1'b1}] <= rp_o_d1;
            end else begin
                k_buf[{rp_o_pair[3:0], 1'b0}] <= rp_o_d0;
                k_buf[{rp_o_pair[3:0], 1'b1}] <= rp_o_d1;
            end
        end
    end

    // ---------------- controller ----------------
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; nxt <= S_IDLE; wcnt <= 4'd0; cnt <= 8'd0;
            pj <= 2'd0; rj <= 1'b0; fin <= 1'b0; lsrc <= 1'b0;
            layer_r <= 3'd0; pos_r <= 9'd0; busy <= 1'b0; done <= 1'b0;
            res_start <= 1'b0; rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0;
            rp_start <= 1'b0; au_start <= 1'b0; add_go <= 1'b0;
            lr_we <= 1'b0; rp_we <= 1'b0; au_we <= 1'b0;
        end else begin
            res_start <= 1'b0; rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0;
            rp_start <= 1'b0; au_start <= 1'b0; add_go <= 1'b0;
            lr_we <= 1'b0; rp_we <= 1'b0; au_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    layer_r <= layer; pos_r <= pos; busy <= 1'b1;
                    fin <= 1'b0; lsrc <= 1'b0; pj <= 2'd0; rj <= 1'b0;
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
                    wcnt <= 4'd3; nxt <= S_L_CLR; pj <= 2'd0; state <= S_DLY;
                end
                // linear pass (wq, wk, wv from xb_buf)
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
                        2'd1: begin pj <= 2'd2; state <= S_L_CLR; end
                        2'd2: begin rj <= 1'b0; cnt <= 8'd0; state <= S_R_LOAD; end
                        default: state <= S_ADD;
                    endcase
                end
                // rope (q then k)
                S_R_LOAD: begin
                    rp_we <= 1'b1; rp_addr <= cnt;
                    rp_data <= rj ? k_buf[cnt[4:0]][23:0] : q_buf[cnt[5:0]][23:0];
                    if (cnt == (rj ? 8'd31 : 8'd63)) begin
                        wcnt <= 4'd3; nxt <= S_R_GO; state <= S_DLY;
                    end else cnt <= cnt + 1;
                end
                S_R_GO: begin rp_start <= 1'b1; state <= S_R_W; end
                S_R_W:  if (rp_done) begin wcnt <= 4'd3; nxt <= S_R_NXT; state <= S_DLY; end
                S_R_NXT: begin
                    cnt <= 8'd0;
                    if (!rj) begin rj <= 1'b1; state <= S_R_LOAD; end
                    else state <= S_A_LOAD;
                end
                // load q, k, v into attn_unit
                S_A_LOAD: begin
                    au_we <= 1'b1;
                    if (cnt < 8'd64) begin
                        au_sel <= 2'd0; au_addr <= cnt[5:0]; au_data <= q_buf[cnt[5:0]][23:0];
                    end else if (cnt < 8'd96) begin
                        au_sel <= 2'd1; au_addr <= {1'b0, cnt[4:0]}; au_data <= k_buf[cnt[4:0]][23:0];
                    end else begin
                        au_sel <= 2'd2; au_addr <= {1'b0, cnt[4:0]}; au_data <= v_buf[cnt[4:0]][23:0];
                    end
                    if (cnt == 8'd127) begin wcnt <= 4'd3; nxt <= S_A_CLR; state <= S_DLY; end
                    else cnt <= cnt + 1;
                end
                S_A_CLR: begin pj <= 2'd3; lsrc <= 1'b1; l_clr <= 1'b1; state <= S_A_GO; end
                S_A_GO:  begin au_start <= 1'b1; state <= S_A_W; end
                S_A_W:   if (au_done) begin wcnt <= 4'd3; nxt <= S_L_GO; state <= S_DLY; end
                // x = x + wo(att)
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