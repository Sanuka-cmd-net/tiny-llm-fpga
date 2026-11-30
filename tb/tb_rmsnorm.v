`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/rms_params.vh"

module tb_rmsnorm;
    localparam XW  = 24;
    localparam DIM = 64;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] xin  [0:`RMS_N*DIM-1];
    reg [31:0] win  [0:`RMS_N*DIM-1];
    reg [31:0] yexp [0:`RMS_N*DIM-1];

    reg                  x_we = 1'b0;
    reg  [7:0]           x_addr = 8'd0;
    reg  signed [XW-1:0] x_data = {XW{1'b0}};
    reg                  start = 1'b0;
    wire                 busy, done, o_we;
    wire [7:0]           w_addr, o_addr;
    wire signed [31:0]   o_data;
    reg  signed [31:0]   w_in = 32'sd0;

    integer cs = 0;
    integer r, ncap, errors, e_case, cyc;
    reg signed [31:0] ycap [0:DIM-1];

    rmsnorm_unit #(.DIM(DIM), .LOG2DIM(6), .XW(XW)) dut (
        .clk(clk), .rst(rst),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .start(start), .busy(busy),
        .w_addr(w_addr), .w_in(w_in),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    always @(posedge clk) w_in <= win[cs*DIM + w_addr];

    always @(posedge clk) begin
        if (o_we) begin
            ycap[o_addr] <= o_data;
            ncap = ncap + 1;
        end
    end

    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/rms_x.mem", xin,  0, `RMS_N*DIM-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/rms_w.mem", win,  0, `RMS_N*DIM-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/rms_y.mem", yexp, 0, `RMS_N*DIM-1);
        errors = 0; ncap = 0; cyc = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `RMS_N; cs = cs + 1) begin
            for (r = 0; r < DIM; r = r + 1) begin
                x_we = 1'b1; x_addr = r; x_data = xin[cs*DIM + r];
                @(negedge clk);
            end
            x_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (r = 0; r < DIM; r = r + 1) begin
                if (ycap[r] !== $signed(yexp[cs*DIM + r])) begin
                    e_case = e_case + 1;
                    if (e_case <= 3)
                        $display("MISMATCH case %0d elem %0d: got %0d expected %0d",
                                 cs, r, ycap[r], $signed(yexp[cs*DIM + r]));
                end
            end
            if (ncap != DIM) e_case = e_case + 1;
            errors = errors + e_case;
            $display("case %0d: cycles %0d  outputs %0d  %s",
                     cs, cyc, ncap, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0) $display("ALL PASS: %0d rmsnorm cases bit-exact", `RMS_N);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule