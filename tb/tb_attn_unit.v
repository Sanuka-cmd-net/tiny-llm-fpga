`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/unit_params.vh"

module tb_attn_unit;
    localparam QW = 24;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] qf   [0:`UNIT_N*64-1];
    reg [31:0] kf   [0:`UNIT_N*32-1];
    reg [31:0] vf   [0:`UNIT_N*32-1];
    reg [31:0] yexp [0:`UNIT_N*64-1];
    reg [31:0] hdr  [0:`UNIT_N*2-1];

    reg                  in_we = 1'b0;
    reg  [1:0]           in_sel = 2'd0;
    reg  [5:0]           in_addr = 6'd0;
    reg  signed [QW-1:0] in_data = {QW{1'b0}};
    reg                  start = 1'b0;
    reg  [2:0]           layer_r = 3'd0;
    reg  [8:0]           pos_r = 9'd0;
    wire                 busy, done, o_we;
    wire [5:0]           o_addr;
    wire signed [31:0]   o_data;

    integer cs, e, errors, e_case, cyc, ncap, total_cyc, bad_calls;
    reg signed [31:0] ocap [0:63];

    attn_unit #(.QW(QW)) dut (
        .clk(clk), .rst(rst),
        .in_we(in_we), .in_sel(in_sel), .in_addr(in_addr), .in_data(in_data),
        .start(start), .layer(layer_r), .pos(pos_r), .busy(busy),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    always @(posedge clk) begin
        if (o_we) begin ocap[o_addr] <= o_data; ncap = ncap + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/unit_q.mem",   qf,   0, `UNIT_N*64-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/unit_k.mem",   kf,   0, `UNIT_N*32-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/unit_v.mem",   vf,   0, `UNIT_N*32-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/unit_y.mem",   yexp, 0, `UNIT_N*64-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/unit_hdr.mem", hdr,  0, `UNIT_N*2-1);
        errors = 0; ncap = 0; cyc = 0; total_cyc = 0; bad_calls = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `UNIT_N; cs = cs + 1) begin
            @(negedge clk);
            layer_r = hdr[cs*2 + 0];
            pos_r   = hdr[cs*2 + 1];
            for (e = 0; e < 64; e = e + 1) begin
                in_we = 1'b1; in_sel = 2'd0; in_addr = e; in_data = qf[cs*64 + e];
                @(negedge clk);
            end
            for (e = 0; e < 32; e = e + 1) begin
                in_we = 1'b1; in_sel = 2'd1; in_addr = e; in_data = kf[cs*32 + e];
                @(negedge clk);
            end
            for (e = 0; e < 32; e = e + 1) begin
                in_we = 1'b1; in_sel = 2'd2; in_addr = e; in_data = vf[cs*32 + e];
                @(negedge clk);
            end
            in_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (e = 0; e < 64; e = e + 1) begin
                if (ocap[e] !== $signed(yexp[cs*64 + e])) begin
                    e_case = e_case + 1;
                    if (errors + e_case <= 6)
                        $display("MISMATCH call %0d (layer %0d pos %0d) elem %0d: got %0d expected %0d",
                                 cs, layer_r, pos_r, e, ocap[e], $signed(yexp[cs*64 + e]));
                end
            end
            if (ncap != 64) e_case = e_case + 1;
            if (e_case != 0) bad_calls = bad_calls + 1;
            errors = errors + e_case;
            total_cyc = total_cyc + cyc;
            if (cs < 4 || cs == `UNIT_N - 1 || e_case != 0)
                $display("call %0d: layer %0d pos %0d  cycles %0d  %s",
                         cs, layer_r, pos_r, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d attention calls (2 layers, pos 0..47) bit-exact, avg %0d cycles",
                     `UNIT_N, total_cyc / `UNIT_N);
        else
            $display("FAIL: %0d errors in %0d of %0d calls", errors, bad_calls, `UNIT_N);
        $finish;
    end
endmodule