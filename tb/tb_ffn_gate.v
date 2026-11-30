`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/ffn_params.vh"

module tb_ffn_gate;
    localparam QW = 24;
    localparam N  = 172;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] h1f  [0:`FFN_N*N-1];
    reg [31:0] h3f  [0:`FFN_N*N-1];
    reg [31:0] gexp [0:`FFN_N*N-1];

    reg                  in_we = 1'b0;
    reg                  in_sel = 1'b0;
    reg  [7:0]           in_addr = 8'd0;
    reg  signed [QW-1:0] in_data = {QW{1'b0}};
    reg                  start = 1'b0;
    wire                 busy, done, o_we;
    wire [7:0]           o_addr;
    wire signed [31:0]   o_data;

    integer cs, e, errors, e_case, cyc, ncap, total_cyc, bad_calls;
    reg signed [31:0] ocap [0:255];

    ffn_gate #(.QW(QW), .N(N)) dut (
        .clk(clk), .rst(rst),
        .in_we(in_we), .in_sel(in_sel), .in_addr(in_addr), .in_data(in_data),
        .start(start), .busy(busy),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    always @(posedge clk) begin
        if (o_we) begin ocap[o_addr] <= o_data; ncap = ncap + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/ffn_h1.mem", h1f,  0, `FFN_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/ffn_h3.mem", h3f,  0, `FFN_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/ffn_g.mem",  gexp, 0, `FFN_N*N-1);
        errors = 0; ncap = 0; cyc = 0; total_cyc = 0; bad_calls = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `FFN_N; cs = cs + 1) begin
            @(negedge clk);
            for (e = 0; e < N; e = e + 1) begin
                in_we = 1'b1; in_sel = 1'b0; in_addr = e; in_data = h1f[cs*N + e];
                @(negedge clk);
            end
            for (e = 0; e < N; e = e + 1) begin
                in_we = 1'b1; in_sel = 1'b1; in_addr = e; in_data = h3f[cs*N + e];
                @(negedge clk);
            end
            in_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (e = 0; e < N; e = e + 1) begin
                if (ocap[e] !== $signed(gexp[cs*N + e])) begin
                    e_case = e_case + 1;
                    if (errors + e_case <= 6)
                        $display("MISMATCH call %0d elem %0d: got %0d expected %0d",
                                 cs, e, ocap[e], $signed(gexp[cs*N + e]));
                end
            end
            if (ncap != N) e_case = e_case + 1;
            if (e_case != 0) bad_calls = bad_calls + 1;
            errors = errors + e_case;
            total_cyc = total_cyc + cyc;
            if (cs < 4 || cs == `FFN_N - 1 || e_case != 0)
                $display("call %0d: cycles %0d  %s",
                         cs, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d ffn_gate calls (172 elements each) bit-exact, avg %0d cycles",
                     `FFN_N, total_cyc / `FFN_N);
        else
            $display("FAIL: %0d errors in %0d of %0d calls", errors, bad_calls, `FFN_N);
        $finish;
    end
endmodule