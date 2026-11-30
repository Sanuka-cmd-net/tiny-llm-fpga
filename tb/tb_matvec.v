`timescale 1ns/1ps
module tb_matvec;
    parameter P = 8;
    localparam ROWS = 64;
    localparam COLS = 64;
    localparam XW = 24;
    localparam MW = 18;
    localparam R  = 20;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg [7:0]  wmem  [0:ROWS*COLS-1];
    reg [31:0] mmem  [0:ROWS-1];
    reg [31:0] xfile [0:COLS-1];
    reg [31:0] expq  [0:ROWS-1];

    reg                  x_we = 1'b0;
    reg  [7:0]           x_addr = 8'd0;
    reg  signed [XW-1:0] x_data = {XW{1'b0}};
    reg                  start = 1'b0;
    wire                 busy, y_valid, done;
    wire [9:0]           w_blk, w_col, m_blk, y_blk;
    reg  [P*8-1:0]       w_data = {(P*8){1'b0}};
    reg  [P*MW-1:0]      m_data;
    wire [P*32-1:0]      y_data;

    matvec_unit #(.P(P), .COLS_MAX(172), .XW(XW), .MW(MW), .R(R)) dut (
        .clk(clk), .rst(rst),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .start(start), .rows(10'd64), .cols(10'd64), .busy(busy),
        .w_blk(w_blk), .w_col(w_col), .w_data(w_data),
        .m_blk(m_blk), .m_data(m_data),
        .y_valid(y_valid), .y_blk(y_blk), .y_data(y_data), .done(done));

    // weight memory model: registered read, rows beyond ROWS read as 0
    integer i;
    always @(posedge clk) begin
        for (i = 0; i < P; i = i + 1) begin
            if (((w_blk * P + i) < ROWS) && (w_col < COLS))
                w_data[i*8 +: 8] <= wmem[(w_blk * P + i) * COLS + w_col];
            else
                w_data[i*8 +: 8] <= 8'd0;
        end
    end

    // M table: combinational read
    integer k;
    always @* begin
        for (k = 0; k < P; k = k + 1) begin
            if ((m_blk * P + k) < ROWS)
                m_data[k*MW +: MW] = mmem[m_blk * P + k][MW-1:0];
            else
                m_data[k*MW +: MW] = {MW{1'b0}};
        end
    end

    // checker
    integer j, errors, checked, r;
    initial begin errors = 0; checked = 0; end
    always @(posedge clk) begin
        if (y_valid) begin
            for (j = 0; j < P; j = j + 1) begin
                if ((y_blk * P + j) < ROWS) begin
                    checked = checked + 1;
                    if ($signed(y_data[j*32 +: 32]) !== $signed(expq[y_blk * P + j])) begin
                        errors = errors + 1;
                        if (errors <= 10)
                            $display("MISMATCH row %0d: got %0d expected %0d",
                                     y_blk * P + j,
                                     $signed(y_data[j*32 +: 32]),
                                     $signed(expq[y_blk * P + j]));
                    end
                end
            end
        end
    end

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/wq.mem",       wmem,  0, ROWS*COLS-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/wq_M.mem",     mmem,  0, ROWS-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/tv_xb.mem",    xfile, 0, COLS-1);
        $readmemh("C:/work/llm-fpga/rtl/mem/tv_q_raw.mem", expq,  0, ROWS-1);
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 1'b0;
        repeat (2) @(negedge clk);
        for (r = 0; r < COLS; r = r + 1) begin
            x_we = 1'b1; x_addr = r; x_data = xfile[r];
            @(negedge clk);
        end
        x_we = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;
        wait (done == 1'b1);
        repeat (3) @(posedge clk);
        if (errors == 0 && checked == ROWS)
            $display("PASS: %0d rows bit-exact (P=%0d)", checked, P);
        else
            $display("FAIL: %0d errors, %0d rows checked", errors, checked);
        $finish;
    end
endmodule