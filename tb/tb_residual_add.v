`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/res_params.vh"

module tb_residual_add;
    localparam XW = 24;
    localparam N  = 64;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] x0f [0:`RES_N*N-1];
    reg [31:0] y1f [0:`RES_N*N-1];
    reg [31:0] y2f [0:`RES_N*N-1];
    reg [31:0] xef [0:`RES_N*N-1];

    reg                  ld_we = 1'b0;
    reg  [7:0]           ld_addr = 8'd0;
    reg  signed [XW-1:0] ld_data = {XW{1'b0}};
    reg                  add_valid = 1'b0;
    reg  [N*32-1:0]      add_vec = {(N*32){1'b0}};
    reg                  start = 1'b0;
    wire                 busy, done, o_we;
    wire [7:0]           o_addr;
    wire signed [XW-1:0] o_data;

    integer cs, e, errors, e_case, cyc, ncap, total_cyc, bad_calls;
    reg signed [31:0] ocap [0:255];

    residual_add #(.N(N), .XW(XW)) dut (
        .clk(clk), .rst(rst),
        .ld_we(ld_we), .ld_addr(ld_addr), .ld_data(ld_data),
        .add_valid(add_valid), .add_vec(add_vec),
        .start(start), .busy(busy),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    always @(posedge clk) begin
        if (o_we) begin ocap[o_addr] <= o_data; ncap = ncap + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/res_x0.mem", x0f, 0, `RES_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/res_y1.mem", y1f, 0, `RES_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/res_y2.mem", y2f, 0, `RES_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/res_xe.mem", xef, 0, `RES_N*N-1);
        errors = 0; ncap = 0; cyc = 0; total_cyc = 0; bad_calls = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `RES_N; cs = cs + 1) begin
            @(negedge clk);
            for (e = 0; e < N; e = e + 1) begin
                ld_we = 1'b1; ld_addr = e; ld_data = x0f[cs*N + e];
                @(negedge clk);
            end
            ld_we = 1'b0;
            for (e = 0; e < N; e = e + 1) add_vec[e*32 +: 32] = y1f[cs*N + e];
            add_valid = 1'b1;
            @(negedge clk);
            add_valid = 1'b0;
            for (e = 0; e < N; e = e + 1) add_vec[e*32 +: 32] = y2f[cs*N + e];
            add_valid = 1'b1;
            @(negedge clk);
            add_valid = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (e = 0; e < N; e = e + 1) begin
                if (ocap[e] !== $signed(xef[cs*N + e])) begin
                    e_case = e_case + 1;
                    if (errors + e_case <= 6)
                        $display("MISMATCH call %0d elem %0d: got %0d expected %0d",
                                 cs, e, ocap[e], $signed(xef[cs*N + e]));
                end
            end
            if (ncap != N) e_case = e_case + 1;
            if (e_case != 0) bad_calls = bad_calls + 1;
            errors = errors + e_case;
            total_cyc = total_cyc + cyc;
            if (cs < 4 || cs == `RES_N - 1 || e_case != 0)
                $display("call %0d: cycles %0d  %s",
                         cs, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d residual_add calls (64 elements, 2 adds each) bit-exact, avg %0d cycles",
                     `RES_N, total_cyc / `RES_N);
        else
            $display("FAIL: %0d errors in %0d of %0d calls", errors, bad_calls, `RES_N);
        $finish;
    end
endmodule