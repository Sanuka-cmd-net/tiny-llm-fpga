`timescale 1ns/1ps
module residual_add #(
    parameter N  = 64,
    parameter XW = 24
)(
    input  wire                  clk,
    input  wire                  rst,
    // load the vector (Q12), e.g. the embedding
    input  wire                  ld_we,
    input  wire [7:0]            ld_addr,
    input  wire signed [XW-1:0]  ld_data,
    // add a whole vector in one cycle: x = x + add_vec (N x 32-bit)
    input  wire                  add_valid,
    input  wire [N*32-1:0]       add_vec,
    // stream the vector out, one element per cycle
    input  wire                  start,
    output reg                   busy,
    output reg                   o_we,
    output reg  [7:0]            o_addr,
    output reg  signed [XW-1:0]  o_data,
    output reg                   done
);
    reg signed [XW-1:0] xm [0:N-1];
    integer i;

    always @(posedge clk) begin
        if (ld_we) begin
            xm[ld_addr] <= ld_data;
        end else if (add_valid) begin
            for (i = 0; i < N; i = i + 1)
                xm[i] <= xm[i] + $signed(add_vec[i*32 +: 32]);
        end
    end

    reg       run;
    reg [7:0] cnt;

    always @(posedge clk) begin
        if (rst) begin
            run <= 1'b0; cnt <= 8'd0; busy <= 1'b0; o_we <= 1'b0; done <= 1'b0;
        end else begin
            done <= 1'b0; o_we <= 1'b0;
            if (!run) begin
                if (start) begin run <= 1'b1; busy <= 1'b1; cnt <= 8'd0; end
            end else begin
                o_we   <= 1'b1;
                o_addr <= cnt;
                o_data <= xm[cnt];
                if (cnt == N - 1) begin
                    run <= 1'b0; busy <= 1'b0; done <= 1'b1;
                end else cnt <= cnt + 1;
            end
        end
    end
endmodule