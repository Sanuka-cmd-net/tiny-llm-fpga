`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/wm_params.vh"

module tb_linear;
    localparam XW = 24;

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

    reg                  in_clr = 1'b0;
    reg                  in_we = 1'b0;
    reg  [7:0]           in_addr = 8'd0;
    reg  signed [XW-1:0] in_data = {XW{1'b0}};
    reg                  start = 1'b0;
    wire                 busy, o_we, done;
    wire [9:0]           o_addr;
    wire signed [31:0]   o_data;

    linear_unit #(.XW(XW)) dut (
        .clk(clk), .rst(rst), .sel(sel_r), .layer(layer_r),
        .rows(rows_r), .cols(cols_r),
        .in_clr(in_clr), .in_we(in_we), .in_addr(in_addr), .in_data(in_data),
        .start(start), .busy(busy),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    integer cs, e, r, errors, e_case, ncap, cyc;
    reg signed [31:0] ocap [0:1023];

    always @(posedge clk) begin
        if (o_we) begin ocap[o_addr] <= o_data; ncap = ncap + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_x.mem",   xfile, 0, `WM_X_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_y.mem",   ymem,  0, `WM_Y_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/wm_hdr.mem", hdr,   0, `WM_N*6-1);
        errors = 0; ncap = 0; cyc = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `WM_N; cs = cs + 1) begin
            @(negedge clk);
            c_sel  = hdr[cs*6+0]; c_layer = hdr[cs*6+1];
            c_rows = hdr[cs*6+2]; c_cols  = hdr[cs*6+3];
            c_xoff = hdr[cs*6+4]; c_yoff  = hdr[cs*6+5];
            sel_r = c_sel; layer_r = c_layer;
            rows_r = c_rows; cols_r = c_cols;
            in_clr = 1'b1;
            @(negedge clk);
            in_clr = 1'b0;
            for (r = 0; r < c_cols; r = r + 1) begin
                in_we = 1'b1; in_addr = r; in_data = xfile[c_xoff + r];
                @(negedge clk);
            end
            in_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (3) @(posedge clk);
            e_case = 0;
            for (e = 0; e < c_rows; e = e + 1) begin
                if (ocap[e] !== $signed(ymem[c_yoff + e])) begin
                    e_case = e_case + 1;
                    if (errors + e_case <= 6)
                        $display("MISMATCH case %0d elem %0d: got %0d expected %0d",
                                 cs, e, ocap[e], $signed(ymem[c_yoff + e]));
                end
            end
            if (ncap != c_rows) e_case = e_case + 1;
            errors = errors + e_case;
            $display("case %0d: sel %0d layer %0d rows %0d cols %0d  cycles %0d  %s",
                     cs, c_sel, c_layer, c_rows, c_cols, cyc,
                     (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d cases bit-exact (linear_unit, streamed in and out)", `WM_N);
        else
            $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule