`timescale 1ns/1ps
`include "C:/work/llm-fpga/rtl/mem/attn_params.vh"

module tb_attn_head;
    localparam QW = 24;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [71:0] kw   [0:`ATTN_WORDS-1];
    reg [71:0] vw   [0:`ATTN_WORDS-1];
    reg [31:0] qin  [0:`ATTN_N*8-1];
    reg [31:0] yexp [0:`ATTN_N*8-1];
    reg [31:0] hdr  [0:`ATTN_N*2-1];

    reg                  q_we = 1'b0;
    reg  [2:0]           q_addr = 3'd0;
    reg  signed [QW-1:0] q_data = {QW{1'b0}};
    reg                  start = 1'b0;
    reg  [9:0]           n_r = 10'd0;
    wire                 busy, done, o_valid;
    wire [9:0]           k_addr, v_addr;
    reg  [71:0]          k_word = 72'd0;
    reg  [71:0]          v_word = 72'd0;
    wire [8*32-1:0]      o_vec;

    integer cs, e, errors, e_case, cyc, off, got;
    reg [8*32-1:0] ocap;

    attn_head #(.QW(QW)) dut (
        .clk(clk), .rst(rst),
        .q_we(q_we), .q_addr(q_addr), .q_data(q_data),
        .start(start), .n(n_r), .busy(busy),
        .k_addr(k_addr), .k_word(k_word),
        .v_addr(v_addr), .v_word(v_word),
        .o_valid(o_valid), .o_vec(o_vec), .done(done));

    // K / V memories: registered read, 1 cycle latency
    always @(posedge clk) begin
        k_word <= kw[off + k_addr];
        v_word <= vw[off + v_addr];
    end

    always @(posedge clk) begin
        if (o_valid) begin ocap <= o_vec; got = got + 1; end
    end
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/attn_k.mem",   kw,   0, `ATTN_WORDS-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/attn_v.mem",   vw,   0, `ATTN_WORDS-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/attn_q.mem",   qin,  0, `ATTN_N*8-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/attn_y.mem",   yexp, 0, `ATTN_N*8-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/attn_hdr.mem", hdr,  0, `ATTN_N*2-1);
        errors = 0; got = 0; cyc = 0; off = 0;
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (cs = 0; cs < `ATTN_N; cs = cs + 1) begin
            n_r = hdr[cs*2 + 0];
            off = hdr[cs*2 + 1];
            for (e = 0; e < 8; e = e + 1) begin
                q_we = 1'b1; q_addr = e; q_data = qin[cs*8 + e];
                @(negedge clk);
            end
            q_we = 1'b0;
            got = 0; cyc = 0;
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            wait (done == 1'b1);
            repeat (2) @(posedge clk);
            e_case = 0;
            for (e = 0; e < 8; e = e + 1) begin
                if ($signed(ocap[e*32 +: 32]) !== $signed(yexp[cs*8 + e])) begin
                    e_case = e_case + 1;
                    if (e_case <= 3)
                        $display("MISMATCH case %0d elem %0d: got %0d expected %0d",
                                 cs, e, $signed(ocap[e*32 +: 32]),
                                 $signed(yexp[cs*8 + e]));
                end
            end
            if (got != 1) e_case = e_case + 1;
            errors = errors + e_case;
            $display("case %0d: n %0d  cycles %0d  %s",
                     cs, n_r, cyc, (e_case == 0) ? "ok" : "MISMATCH");
        end
        if (errors == 0) $display("ALL PASS: %0d attention-head cases bit-exact", `ATTN_N);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule