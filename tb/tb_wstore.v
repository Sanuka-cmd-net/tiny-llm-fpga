`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/wm_params.vh"

module tb_wstore;
    parameter P = 64;
    localparam XW = 24;
    localparam MW = 18;
    localparam R  = 20;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] xfile [0:`WM_X_TOTAL-1];
    reg [31:0] ymem  [0:`WM_Y_TOTAL-1];
    reg [31:0] hdr   [0:`WM_N*6-1];

    integer c_sel, c_layer, c_rows, c_cols, c_xoff, c_yoff;
    reg [9:0] rows_r = 10'd0;
    reg [9:0] cols_r = 10'd0;
    reg [2:0] sel_r = 3'd0;
    reg [2:0] layer_r = 3'd0;

    reg                  x_clr = 1'b0;
    reg                  x_we = 1'b0;
    reg  [7:0]           x_addr = 8'd0;
    reg  signed [XW-1:0] x_data = {XW{1'b0}};
    reg                  start = 1'b0;
    wire                 busy, y_valid, done;
    wire [9:0]           w_blk, w_col, m_blk, y_blk;
    wire [P*8-1:0]       w_data;
    wire [P*MW-1:0]      m_data;
    wire [P*32-1:0]      y_data;

    matvec_unit #(.P(P), .COLS_MAX(172), .XW(XW), .MW(MW), .R(R)) dut (
        .clk(clk), .rst(rst),
        .x_clr(x_clr), .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .start(start), .rows(rows_r), .cols(cols_r), .busy(busy),
        .w_blk(w_blk), .w_col(w_col), .w_data(w_data),
        .m_blk(m_blk), .m_data(m_data),
        .y_valid(y_valid), .y_blk(y_blk), .y_data(y_data), .done(done));

    weight_store #(.P(P), .MW(MW)) ws (
        .clk(clk), .sel(sel_r), .layer(layer_r),
        .w_blk(w_blk), .w_col(w_col), .w_data(w_data),
        .m_blk(m_blk), .m_data(m_data));

    integer cyc = 0;
    always @(posedge clk) if (busy) cyc = cyc + 1;

    integer j, errors, checked, cs, r, err_start;
    initial begin errors = 0; checked = 0; end

    always @(posedge clk) begin
        if (y_valid) begin
            for (j = 0; j < P; j = j + 1) begin
                if ((y_blk * P + j) < c_rows) begin
                    checked = checked + 1;
                    if ($signed(y_data[j*32 +: 32]) !==
                        $signed(ymem[c_yoff + y_blk * P + j])) begin
                        errors = errors + 1;
                        if (errors <= 10)
                            $display("MISMATCH case %0d row %0d: got %0d expected %0d",
                                     cs, y_blk * P + j,
                                     $signed(y_data[j*32 +: 32]),
                                     $signed(ymem[c_yoff + y_blk * P + j]));
                    end
                end
            end
        end
    end

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_x.mem",   xfile, 0, `WM_X_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_y.mem",   ymem,  0, `WM_Y_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_hdr.mem", hdr,   0, `WM_N*6-1);
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `WM_N; cs = cs + 1) begin
            c_sel  = hdr[cs*6+0]; c_layer = hdr[cs*6+1];
            c_rows = hdr[cs*6+2]; c_cols  = hdr[cs*6+3];
            c_xoff = hdr[cs*6+4]; c_yoff  = hdr[cs*6+5];
            sel_r = c_sel; layer_r = c_layer;
            rows_r = c_rows; cols_r = c_cols;
            err_start = errors;
            x_clr = 1'b1;
            @(negedge clk);
            x_clr = 1'b0;
            for (r = 0; r < c_cols; r = r + 1) begin
                x_we = 1'b1; x_addr = r; x_data = xfile[c_xoff + r];
                @(negedge clk);
            end
            x_we = 1'b0;
            cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (3) @(posedge clk);
            $display("case %0d: sel %0d layer %0d rows %0d cols %0d  cycles %0d  %s",
                     cs, c_sel, c_layer, c_rows, c_cols, cyc,
                     (errors == err_start) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d cases, %0d rows bit-exact (weight_store + matvec)", `WM_N, checked);
        else
            $display("FAIL: %0d errors in %0d rows", errors, checked);
        $finish;
    end
endmodule