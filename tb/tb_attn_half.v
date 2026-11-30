`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/ah_params.vh"

module tb_attn_half;
    localparam N = 64;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] xf  [0:`AH_N*N-1];
    reg [31:0] yf  [0:`AH_N*N-1];
    reg [31:0] hdr [0:`AH_N*2-1];

    reg  [2:0]          layer_r = 3'd0;
    reg  [8:0]          pos_r = 9'd0;
    reg                 ld_we = 1'b0;
    reg  [7:0]          ld_addr = 8'd0;
    reg  signed [23:0]  ld_data = 24'sd0;
    reg                 start = 1'b0;
    wire                busy, done, o_we;
    wire [7:0]          o_addr;
    wire signed [23:0]  o_data;

    attn_half dut (
        .clk(clk), .rst(rst), .layer(layer_r), .pos(pos_r),
        .ld_we(ld_we), .ld_addr(ld_addr), .ld_data(ld_data),
        .start(start), .busy(busy),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done));

    integer cs, e, errors, e_case, cyc, ncap, bad_calls;
    reg signed [31:0] ocap [0:255];

    always @(posedge clk) begin
        if (o_we) begin ocap[o_addr] <= o_data; ncap = ncap + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/ah_x.mem",   xf,  0, `AH_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/ah_y.mem",   yf,  0, `AH_N*N-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/ah_hdr.mem", hdr, 0, `AH_N*2-1);
        errors = 0; ncap = 0; cyc = 0; bad_calls = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `AH_N; cs = cs + 1) begin
            @(negedge clk);
            layer_r = hdr[cs*2 + 0];
            pos_r   = hdr[cs*2 + 1];
            for (e = 0; e < N; e = e + 1) begin
                ld_we = 1'b1; ld_addr = e; ld_data = xf[cs*N + e];
                @(negedge clk);
            end
            ld_we = 1'b0;
            ncap = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (3) @(posedge clk);
            e_case = 0;
            for (e = 0; e < N; e = e + 1) begin
                if (ocap[e] !== $signed(yf[cs*N + e])) begin
                    e_case = e_case + 1;
                    if (errors + e_case <= 6)
                        $display("MISMATCH call %0d (layer %0d pos %0d) elem %0d: got %0d expected %0d",
                                 cs, layer_r, pos_r, e, ocap[e], $signed(yf[cs*N + e]));
                end
            end
            if (ncap != N) e_case = e_case + 1;
            if (e_case != 0) bad_calls = bad_calls + 1;
            errors = errors + e_case;
            if (cs < 4 || cs == `AH_N - 1 || e_case != 0)
                $display("call %0d: layer %0d pos %0d  cycles %0d  %s",
                         cs, layer_r, pos_r, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0)
            $display("ALL PASS: %0d attention-half calls (layers 0 and 1, pos 0..11) bit-exact", `AH_N);
        else
            $display("FAIL: %0d errors in %0d of %0d calls", errors, bad_calls, `AH_N);
        $finish;
    end
endmodule