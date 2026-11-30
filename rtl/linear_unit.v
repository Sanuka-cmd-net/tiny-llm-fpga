`timescale 1ns/1ps
module linear_unit #(
    parameter P  = 64,
    parameter XW = 24,
    parameter MW = 18,
    parameter R  = 20
)(
    input  wire                  clk,
    input  wire                  rst,
    input  wire [2:0]            sel,     // 0 wq,1 wk,2 wv,3 wo,4 w1,5 w3,6 w2,7 wcls
    input  wire [2:0]            layer,
    input  wire [9:0]            rows,
    input  wire [9:0]            cols,
    // x vector in (Q12): pulse in_clr once, then write cols elements
    input  wire                  in_clr,
    input  wire                  in_we,
    input  wire [7:0]            in_addr,
    input  wire signed [XW-1:0]  in_data,
    // start must come at least 2 cycles after the last in_we
    input  wire                  start,
    output reg                   busy,
    // result stream: rows elements
    output reg                   o_we,
    output reg  [9:0]            o_addr,
    output reg  signed [31:0]    o_data,
    output reg                   done
);
    wire [9:0]       w_blk, w_col, m_blk, y_blk;
    wire [P*8-1:0]   w_data;
    wire [P*MW-1:0]  m_data;
    wire             y_valid, mv_busy, mv_done;
    wire [P*32-1:0]  y_data;

    matvec_unit #(.P(P), .COLS_MAX(172), .XW(XW), .MW(MW), .R(R)) mv (
        .clk(clk), .rst(rst),
        .x_clr(in_clr), .x_we(in_we), .x_addr(in_addr), .x_data(in_data),
        .start(start), .rows(rows), .cols(cols), .busy(mv_busy),
        .w_blk(w_blk), .w_col(w_col), .w_data(w_data),
        .m_blk(m_blk), .m_data(m_data),
        .y_valid(y_valid), .y_blk(y_blk), .y_data(y_data), .done(mv_done));

    weight_store #(.P(P), .MW(MW)) ws (
        .clk(clk), .sel(sel), .layer(layer),
        .w_blk(w_blk), .w_col(w_col), .w_data(w_data),
        .m_blk(m_blk), .m_data(m_data));

    // number of row blocks = ceil(rows / 64)
    wire [9:0] nb = (rows + 10'd63) >> 6;

    reg [P*32-1:0] blk_r;
    reg [9:0]      base_r;
    reg            last_r;
    reg            run;
    reg [6:0]      cnt;

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; done <= 1'b0; o_we <= 1'b0;
            run <= 1'b0; cnt <= 7'd0; last_r <= 1'b0; base_r <= 10'd0;
            o_addr <= 10'd0; o_data <= 32'sd0; blk_r <= {(P*32){1'b0}};
        end else begin
            o_we <= 1'b0; done <= 1'b0;
            if (start) busy <= 1'b1;
            if (y_valid) begin
                blk_r  <= y_data;
                base_r <= {y_blk[3:0], 6'b000000};
                last_r <= (y_blk == nb - 1);
                run    <= 1'b1;
                cnt    <= 7'd0;
            end else if (run) begin
                o_we   <= 1'b1;
                o_addr <= base_r + cnt;
                o_data <= blk_r[cnt*32 +: 32];
                if (cnt == 7'd63 || (base_r + cnt + 1 >= rows)) begin
                    run <= 1'b0;
                    if (last_r) begin done <= 1'b1; busy <= 1'b0; end
                end else cnt <= cnt + 1;
            end
        end
    end
endmodule