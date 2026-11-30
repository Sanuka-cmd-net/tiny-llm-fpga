`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/rope_params.vh"

module tb_rope;
    localparam VW = 24;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] xin  [0:`ROPE_TOTAL-1];
    reg [31:0] yexp [0:`ROPE_TOTAL-1];
    reg [31:0] hdr  [0:`ROPE_N*3-1];

    reg                  v_we = 1'b0;
    reg  [7:0]           v_addr = 8'd0;
    reg  signed [VW-1:0] v_data = {VW{1'b0}};
    reg                  start = 1'b0;
    reg  [7:0]           npairs_r = 8'd0;
    reg  [8:0]           pos_r = 9'd0;
    wire                 busy, done, o_we;
    wire [7:0]           o_pair;
    wire signed [31:0]   o_d0, o_d1;

    integer cs, r, ncap, errors, e_case, cyc, n_el, off;
    reg signed [31:0] ycap [0:63];

    rope_unit #(.VW(VW)) dut (
        .clk(clk), .rst(rst),
        .v_we(v_we), .v_addr(v_addr), .v_data(v_data),
        .start(start), .npairs(npairs_r), .pos(pos_r), .busy(busy),
        .o_we(o_we), .o_pair(o_pair), .o_d0(o_d0), .o_d1(o_d1), .done(done));

    always @(posedge clk) begin
        if (o_we) begin
            ycap[2*o_pair]     <= o_d0;
            ycap[2*o_pair + 1] <= o_d1;
            ncap = ncap + 1;
        end
    end

    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/rope_x.mem",   xin,  0, `ROPE_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/rope_y.mem",   yexp, 0, `ROPE_TOTAL-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/rope_hdr.mem", hdr,  0, `ROPE_N*3-1);
        errors = 0; ncap = 0; cyc = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `ROPE_N; cs = cs + 1) begin
            npairs_r = hdr[cs*3 + 0];
            pos_r    = hdr[cs*3 + 1];
            off      = hdr[cs*3 + 2];
            n_el     = 2 * npairs_r;
            for (r = 0; r < n_el; r = r + 1) begin
                v_we = 1'b1; v_addr = r; v_data = xin[off + r];
                @(negedge clk);
            end
            v_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (r = 0; r < n_el; r = r + 1) begin
                if (ycap[r] !== $signed(yexp[off + r])) begin
                    e_case = e_case + 1;
                    if (e_case <= 3)
                        $display("MISMATCH case %0d elem %0d: got %0d expected %0d",
                                 cs, r, ycap[r], $signed(yexp[off + r]));
                end
            end
            if (ncap != npairs_r) e_case = e_case + 1;
            errors = errors + e_case;
            $display("case %0d: pairs %0d pos %0d cycles %0d  %s",
                     cs, npairs_r, pos_r, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0) $display("ALL PASS: %0d rope cases bit-exact", `ROPE_N);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule