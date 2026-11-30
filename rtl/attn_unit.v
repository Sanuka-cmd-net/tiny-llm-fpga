`timescale 1ns/1ps
module attn_unit #(
    parameter QW     = 24,
    parameter LAYERS = 5,
    parameter MAXN   = 512
)(
    input  wire                  clk,
    input  wire                  rst,
    // load vectors (Q12): sel 0 = q (64), sel 1 = k (32), sel 2 = v (32)
    input  wire                  in_we,
    input  wire [1:0]            in_sel,
    input  wire [5:0]            in_addr,
    input  wire signed [QW-1:0]  in_data,
    input  wire                  start,
    input  wire [2:0]            layer,
    input  wire [8:0]            pos,
    output reg                   busy,
    // result stream: 64 elements (head*8 + e)
    output wire                  o_we,
    output wire [5:0]            o_addr,
    output wire signed [31:0]    o_data,
    output reg                   done
);
    localparam S_IDLE = 2'd0, S_KV = 2'd1, S_RUN = 2'd2, S_STREAM = 2'd3;

    reg [1:0] state;
    reg [2:0] layer_r;
    reg [8:0] pos_r;
    reg [9:0] n_r;
    reg [5:0] idx;
    reg       h_start;

    // ---- k / v input registers ----
    reg signed [QW-1:0] kin [0:31];
    reg signed [QW-1:0] vin [0:31];
    always @(posedge clk) begin
        if (in_we && in_sel == 2'd1) kin[in_addr[4:0]] <= in_data;
        if (in_we && in_sel == 2'd2) vin[in_addr[4:0]] <= in_data;
    end

    // ---- 9-bit quantizers (same math as Python qclip) ----
    function signed [8:0] qk9;          // shift 9, rounding +256
        input signed [QW-1:0] v;
        reg signed [QW:0] t0;
        begin
            t0 = {v[QW-1], v};
            t0 = t0 + 256;
            t0 = t0 >>> 9;
            if (t0 > 255)       qk9 = 9'sd255;
            else if (t0 < -255) qk9 = -9'sd255;
            else                qk9 = t0[8:0];
        end
    endfunction

    function signed [8:0] qv7;          // shift 7, rounding +64
        input signed [QW-1:0] v;
        reg signed [QW:0] t0;
        begin
            t0 = {v[QW-1], v};
            t0 = t0 + 64;
            t0 = t0 >>> 7;
            if (t0 > 255)       qv7 = 9'sd255;
            else if (t0 < -255) qv7 = -9'sd255;
            else                qv7 = t0[8:0];
        end
    endfunction

    wire kv_we = (state == S_KV);
    wire [7:0]       hov;
    wire [8*256-1:0] hvec_all;

    genvar kh, hh, ii;
    generate
        for (kh = 0; kh < 4; kh = kh + 1) begin : kvh
            reg [71:0] km [0:LAYERS*MAXN-1];
            reg [71:0] vm [0:LAYERS*MAXN-1];
            reg [71:0] kd, vd;
            wire [9:0]  ka0, va0;
            wire [11:0] waddr   = layer_r * MAXN + pos_r;
            wire [11:0] raddr_k = layer_r * MAXN + ka0;
            wire [11:0] raddr_v = layer_r * MAXN + va0;
            wire [71:0] kword_w, vword_w;
            for (ii = 0; ii < 8; ii = ii + 1) begin : pk
                assign kword_w[ii*9 +: 9] = qk9(kin[kh*8 + ii]);
                assign vword_w[ii*9 +: 9] = qv7(vin[kh*8 + ii]);
            end
            always @(posedge clk) begin
                if (kv_we) begin
                    km[waddr] <= kword_w;
                    vm[waddr] <= vword_w;
                end
                kd <= km[raddr_k];
                vd <= vm[raddr_v];
            end

            for (hh = 0; hh < 2; hh = hh + 1) begin : hd
                wire [9:0]   ka, va;
                wire         ov, dn;
                wire [255:0] hv;
                attn_head #(.QW(QW), .MAXN(MAXN)) u (
                    .clk(clk), .rst(rst),
                    .q_we(in_we && (in_sel == 2'd0) && (in_addr[5:3] == (kh*2 + hh))),
                    .q_addr(in_addr[2:0]), .q_data(in_data),
                    .start(h_start), .n(n_r), .busy(),
                    .k_addr(ka), .k_word(kd),
                    .v_addr(va), .v_word(vd),
                    .o_valid(ov), .o_vec(hv), .done(dn));
                assign hov[kh*2 + hh] = ov;
                assign hvec_all[(kh*2 + hh)*256 +: 256] = hv;
                if (hh == 0) begin : lead
                    assign ka0 = ka;
                    assign va0 = va;
                end
            end
        end
    endgenerate

    // ---- control ----
    reg [8*256-1:0] ovec_all;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; h_start <= 1'b0;
            idx <= 6'd0; layer_r <= 3'd0; pos_r <= 9'd0; n_r <= 10'd0;
            ovec_all <= {(8*256){1'b0}};
        end else begin
            done <= 1'b0; h_start <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy    <= 1'b1;
                    layer_r <= layer;
                    pos_r   <= pos;
                    n_r     <= pos + 1;
                    state   <= S_KV;
                end
                S_KV: begin                      // KV words are written this cycle
                    h_start <= 1'b1;
                    state   <= S_RUN;
                end
                S_RUN: if (hov[0]) begin
                    ovec_all <= hvec_all;
                    idx      <= 6'd0;
                    state    <= S_STREAM;
                end
                S_STREAM: begin
                    if (idx == 6'd63) begin
                        done <= 1'b1; busy <= 1'b0; state <= S_IDLE;
                    end else idx <= idx + 1;
                end
            endcase
        end
    end

    assign o_we   = (state == S_STREAM);
    assign o_addr = idx;
    assign o_data = ovec_all[idx*32 +: 32];
endmodule