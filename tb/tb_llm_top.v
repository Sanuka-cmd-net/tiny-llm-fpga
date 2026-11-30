`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/top_params.vh"

module tb_llm_top;
    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] tokf [0:`TOP_N-1];

    reg  [8:0] token_in = 9'd0;
    reg  [8:0] pos_r = 9'd0;
    reg        start = 1'b0;
    wire       busy, done;
    wire [8:0] token_out;

    llm_top dut (
        .clk(clk), .rst(rst), .token_in(token_in), .pos(pos_r),
        .start(start), .busy(busy), .token_out(token_out), .done(done));

    integer p, cyc, errors, total_cyc, fd;
    reg [8:0] cur;

    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/top_tok.mem", tokf, 0, `TOP_N-1);
        errors = 0; cyc = 0; total_cyc = 0; cur = 9'd1;
        fd = $fopen("C:/work/llm-fpga/golden/tokens_chip.txt", "w");
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (p = 0; p < `TOP_N && errors == 0; p = p + 1) begin
            @(negedge clk);
            token_in = cur; pos_r = p; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            total_cyc = total_cyc + cyc;
            $fdisplay(fd, "%0d", token_out);
            if (token_out !== tokf[p][8:0]) begin
                errors = errors + 1;
                $display("MISMATCH pos %0d  in %0d  chip %0d  expected %0d",
                         p, cur, token_out, tokf[p][8:0]);
            end else begin
                $display("pos %0d  in %0d  out %0d  cycles %0d  ok",
                         p, cur, token_out, cyc);
            end
            cur = token_out;
        end
        $fclose(fd);
        if (errors == 0)
            $display("ALL PASS: chip generated %0d tokens, all equal to the integer model, avg %0d cycles/token",
                     `TOP_N, total_cyc / `TOP_N);
        else
            $display("FAIL: first mismatch above");
        $finish;
    end
endmodule