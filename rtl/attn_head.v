`timescale 1ns/1ps
module attn_head #(
    parameter QW       = 24,
    parameter MAXN     = 512,
    parameter EXP_FILE = "C:/work/llm-fpga/rtl/mem/exp_lut.mem"
)(
    input  wire                  clk,
    input  wire                  rst,
    // q vector of this head (8 elements, Q12)
    input  wire                  q_we,
    input  wire [2:0]            q_addr,
    input  wire signed [QW-1:0]  q_data,
    input  wire                  start,
    input  wire [9:0]            n,          // number of positions (pos+1)
    output reg                   busy,
    // K / V cache words: 8 x 9-bit signed; registered read, 1 cycle latency
    output wire [9:0]            k_addr,
    input  wire [71:0]           k_word,
    output wire [9:0]            v_addr,
    input  wire [71:0]           v_word,
    // result: 8 x 32-bit
    output reg                   o_valid,
    output reg  [8*32-1:0]       o_vec,
    output reg                   done
);
    localparam INV    = 23170;
    localparam DW     = QW + 12;
    localparam PW     = DW + 16;
    localparam S_IDLE = 3'd0, S_A = 3'd1, S_C = 3'd2, S_DIV = 3'd3, S_OUT = 3'd4;

    reg [2:0] state;
    reg [9:0] cnt;
    reg [4:0] kk;

    reg signed [QW-1:0] qv [0:7];
    always @(posedge clk) if (q_we) qv[q_addr] <= q_data;

    assign k_addr = cnt;
    assign v_addr = cnt;

    // ================= phase A: scores =================
    wire issueA = (state == S_A) && (cnt < n);
    reg [8*(QW+9)-1:0] mflat;
    genvar gi;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : mulk
            always @(posedge clk)
                mflat[gi*(QW+9) +: (QW+9)] <= $signed(k_word[gi*9 +: 9]) * qv[gi];
        end
    endgenerate

    (* use_dsp = "no" *) wire signed [DW-1:0] sum8 =
          $signed(mflat[0*(QW+9) +: (QW+9)]) + $signed(mflat[1*(QW+9) +: (QW+9)])
        + $signed(mflat[2*(QW+9) +: (QW+9)]) + $signed(mflat[3*(QW+9) +: (QW+9)])
        + $signed(mflat[4*(QW+9) +: (QW+9)]) + $signed(mflat[5*(QW+9) +: (QW+9)])
        + $signed(mflat[6*(QW+9) +: (QW+9)]) + $signed(mflat[7*(QW+9) +: (QW+9)]);

    reg signed [DW-1:0] dot_r;
    reg signed [PW-1:0] psc;
    wire signed [23:0]  sc8 = psc >>> 23;

    reg av1, av2, av3, av4;
    reg [9:0] ta1, ta2, ta3, ta4;
    reg signed [23:0] mx;
    reg signed [23:0] sbuf [0:MAXN-1];

    always @(posedge clk) begin
        if (rst) begin
            av1 <= 1'b0; av2 <= 1'b0; av3 <= 1'b0; av4 <= 1'b0;
        end else begin
            av1 <= issueA; av2 <= av1; av3 <= av2; av4 <= av3;
        end
        ta1 <= cnt; ta2 <= ta1; ta3 <= ta2; ta4 <= ta3;
        dot_r <= sum8;
        psc   <= dot_r * INV;
        if (av4) sbuf[ta4] <= sc8;
        if (state == S_IDLE)             mx <= 24'sh800000;
        else if (av4 && (sc8 > mx))      mx <= sc8;
    end

    // ================= phase C: softmax weights and V mix =================
    wire issueC = (state == S_C) && (cnt < n);
    reg signed [23:0] sc_r;
    reg [11:0]        d_r;
    reg [16:0]        p_r;
    reg [31:0]        exp_rom [0:4095];
    initial $readmemh(EXP_FILE, exp_rom);
    reg [71:0]        vw1, vw2;
    reg               cv1, cv2, cv3, cv4;
    reg [25:0]        S;
    wire signed [24:0] diff = mx - sc_r;

    always @(posedge clk) begin
        if (rst) begin
            cv1 <= 1'b0; cv2 <= 1'b0; cv3 <= 1'b0; cv4 <= 1'b0;
        end else begin
            cv1 <= issueC; cv2 <= cv1; cv3 <= cv2; cv4 <= cv3;
        end
        sc_r <= sbuf[(cnt < n) ? cnt : 10'd0];
        d_r  <= (diff > 25'sd4095) ? 12'd4095 : diff[11:0];
        p_r  <= exp_rom[d_r][16:0];
        vw1  <= v_word;
        vw2  <= vw1;
        if (state == S_IDLE || state == S_A) S <= 26'd0;
        else if (cv3)                        S <= S + p_r;
    end

    wire div_load = (state == S_C) && (cnt == n + 4);
    wire div_step = (state == S_DIV);
    wire [8*32-1:0] ovec_w;

    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : av
            reg signed [26:0] mvr;
            reg signed [39:0] accr;
            always @(posedge clk) begin
                mvr <= $signed({1'b0, p_r}) * $signed(vw2[gi*9 +: 9]);
                if (state == S_IDLE || state == S_A) accr <= 40'sd0;
                else if (cv4)                        accr <= accr + mvr;
            end

            // exact floor division of (accr << 7) by S, 16 quotient bits
            wire signed [47:0] acc_e = {{8{accr[39]}}, accr} << 7;
            wire               neg_e = acc_e[47];
            wire        [47:0] mag_e = neg_e ? (~acc_e + 1'b1) : acc_e;
            reg  [27:0] R;
            reg  [15:0] nlo, qq;
            reg         ng;
            wire [27:0] Rn = {R[26:0], nlo[15]};
            always @(posedge clk) begin
                if (div_load) begin
                    ng  <= neg_e;
                    R   <= mag_e[43:16];
                    nlo <= mag_e[15:0];
                    qq  <= 16'd0;
                end else if (div_step) begin
                    nlo <= {nlo[14:0], 1'b0};
                    if (Rn >= {2'b00, S}) begin
                        R  <= Rn - {2'b00, S};
                        qq <= {qq[14:0], 1'b1};
                    end else begin
                        R  <= Rn;
                        qq <= {qq[14:0], 1'b0};
                    end
                end
            end
            wire [15:0]        qa  = qq + ((R != 28'd0) ? 16'd1 : 16'd0);
            wire signed [31:0] res = ng ? -$signed({16'd0, qa}) : $signed({16'd0, qq});
            assign ovec_w[gi*32 +: 32] = res;
        end
    endgenerate

    // ================= control =================
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; o_valid <= 1'b0;
            cnt <= 10'd0; kk <= 5'd0; o_vec <= {(8*32){1'b0}};
        end else begin
            done <= 1'b0; o_valid <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; cnt <= 10'd0; state <= S_A;
                end
                S_A: begin
                    if (cnt == n + 3) begin cnt <= 10'd0; state <= S_C; end
                    else cnt <= cnt + 1;
                end
                S_C: begin
                    if (cnt == n + 4) begin state <= S_DIV; kk <= 5'd0; end
                    else cnt <= cnt + 1;
                end
                S_DIV: begin
                    if (kk == 5'd15) state <= S_OUT;
                    else kk <= kk + 1;
                end
                S_OUT: begin
                    o_vec <= ovec_w; o_valid <= 1'b1; done <= 1'b1;
                    busy <= 1'b0; state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule