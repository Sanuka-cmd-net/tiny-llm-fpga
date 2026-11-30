`timescale 1ns/1ps
module head_unit (
    input  wire                 clk,
    input  wire                 rst,
    // load the final x (Q12) before start
    input  wire                 ld_we,
    input  wire [7:0]           ld_addr,
    input  wire signed [23:0]   ld_data,
    input  wire                 start,
    output reg                  busy,
    output reg  [8:0]           tok,      // argmax of the 512 logits
    output reg                  done
);
    localparam H_IDLE = 4'd0, H_DLY = 4'd1, H_RMS_GO = 4'd2, H_RMS_W = 4'd3,
               H_L_CLR = 4'd4, H_L_LOAD = 4'd5, H_L_GO = 4'd6, H_L_W = 4'd7,
               H_FIN = 4'd8;

    reg [3:0] state, nxt;
    reg [3:0] wcnt;
    reg [7:0] cnt;
    reg       rms_start, l_clr, l_start, am_clr;
    reg               lr_we;
    reg [7:0]         lr_addr;
    reg signed [23:0] lr_data;

    reg signed [23:0] xb_buf [0:63];

    // ---- final rmsnorm ----
    wire [7:0]         rms_w_addr;
    reg  signed [31:0] rms_w_in;
    wire               rms_o_we, rms_done;
    wire [7:0]         rms_o_addr;
    wire signed [31:0] rms_o_data;
    reg [31:0] rms_rom [0:63];
    initial $readmemh("C:/work/llm-fpga/rtl/mem/rms_final.mem", rms_rom);
    always @(posedge clk) rms_w_in <= rms_rom[rms_w_addr[5:0]];

    rmsnorm_unit rms (
        .clk(clk), .rst(rst),
        .x_we(ld_we), .x_addr(ld_addr), .x_data(ld_data),
        .start(rms_start), .busy(),
        .w_addr(rms_w_addr), .w_in(rms_w_in),
        .o_we(rms_o_we), .o_addr(rms_o_addr), .o_data(rms_o_data), .done(rms_done));

    // ---- wcls (512 logits) ----
    wire               lin_o_we, lin_done;
    wire [9:0]         lin_o_addr;
    wire signed [31:0] lin_o_data;
    linear_unit #(.XW(24)) lin (
        .clk(clk), .rst(rst), .sel(3'd7), .layer(3'd0),
        .rows(10'd512), .cols(10'd64),
        .in_clr(l_clr), .in_we(lr_we), .in_addr(lr_addr), .in_data(lr_data),
        .start(l_start), .busy(),
        .o_we(lin_o_we), .o_addr(lin_o_addr), .o_data(lin_o_data), .done(lin_done));

    // ---- capture rmsnorm output, running argmax over the logits ----
    reg signed [31:0] best;
    reg [8:0]         bidx;
    always @(posedge clk) begin
        if (rms_o_we) xb_buf[rms_o_addr[5:0]] <= rms_o_data[23:0];
        if (am_clr) begin
            best <= 32'sh80000000; bidx <= 9'd0;
        end else if (lin_o_we && (lin_o_data > best)) begin
            best <= lin_o_data; bidx <= lin_o_addr[8:0];
        end
    end

    // ---- controller ----
    always @(posedge clk) begin
        if (rst) begin
            state <= H_IDLE; nxt <= H_IDLE; wcnt <= 4'd0; cnt <= 8'd0;
            busy <= 1'b0; done <= 1'b0; tok <= 9'd0;
            rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0; am_clr <= 1'b0;
            lr_we <= 1'b0;
        end else begin
            rms_start <= 1'b0; l_clr <= 1'b0; l_start <= 1'b0; am_clr <= 1'b0;
            lr_we <= 1'b0; done <= 1'b0;
            case (state)
                H_IDLE: if (start) begin
                    busy <= 1'b1; wcnt <= 4'd3; nxt <= H_RMS_GO; state <= H_DLY;
                end
                H_DLY: begin
                    if (wcnt == 4'd0) state <= nxt;
                    else wcnt <= wcnt - 1;
                end
                H_RMS_GO: begin rms_start <= 1'b1; state <= H_RMS_W; end
                H_RMS_W:  if (rms_done) begin
                    wcnt <= 4'd3; nxt <= H_L_CLR; state <= H_DLY;
                end
                H_L_CLR: begin l_clr <= 1'b1; am_clr <= 1'b1; cnt <= 8'd0; state <= H_L_LOAD; end
                H_L_LOAD: begin
                    lr_we <= 1'b1; lr_addr <= cnt; lr_data <= xb_buf[cnt[5:0]];
                    if (cnt == 8'd63) begin wcnt <= 4'd3; nxt <= H_L_GO; state <= H_DLY; end
                    else cnt <= cnt + 1;
                end
                H_L_GO: begin l_start <= 1'b1; state <= H_L_W; end
                H_L_W:  if (lin_done) begin wcnt <= 4'd3; nxt <= H_FIN; state <= H_DLY; end
                H_FIN: begin
                    tok <= bidx; done <= 1'b1; busy <= 1'b0; state <= H_IDLE;
                end
                default: state <= H_IDLE;
            endcase
        end
    end
endmodule