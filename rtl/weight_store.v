`timescale 1ns/1ps
module weight_store #(
    parameter P  = 64,
    parameter MW = 18
)(
    input  wire                 clk,
    input  wire [2:0]           sel,     // 0 wq,1 wk,2 wv,3 wo,4 w1,5 w3,6 w2,7 wcls
    input  wire [2:0]           layer,
    input  wire [9:0]           w_blk,
    input  wire [9:0]           w_col,
    output reg  [P*8-1:0]       w_data,  // exactly 3 cycles latency
    input  wire [9:0]           m_blk,
    output reg  [P*MW-1:0]      m_data   // combinational
);
    (* ram_style = "block" *) reg [P*8-1:0] r_wq [0:319];
    (* ram_style = "block" *) reg [P*8-1:0] r_wk [0:319];
    (* ram_style = "block" *) reg [P*8-1:0] r_wv [0:319];
    (* ram_style = "block" *) reg [P*8-1:0] r_wo [0:319];
    (* ram_style = "block" *) reg [P*8-1:0] r_w1 [0:959];
    (* ram_style = "block" *) reg [P*8-1:0] r_w3 [0:959];
    (* ram_style = "block" *) reg [P*8-1:0] r_w2 [0:859];
    (* ram_style = "block" *) reg [P*8-1:0] r_wc [0:511];

    reg [P*MW-1:0] m_wq [0:4];
    reg [P*MW-1:0] m_wk [0:4];
    reg [P*MW-1:0] m_wv [0:4];
    reg [P*MW-1:0] m_wo [0:4];
    reg [P*MW-1:0] m_w1 [0:14];
    reg [P*MW-1:0] m_w3 [0:14];
    reg [P*MW-1:0] m_w2 [0:4];
    reg [P*MW-1:0] m_wc [0:7];

    initial begin
        $readmemh("C:/work/llm-fpga/rtl/mem/wq_p.mem",   r_wq);
        $readmemh("C:/work/llm-fpga/rtl/mem/wk_p.mem",   r_wk);
        $readmemh("C:/work/llm-fpga/rtl/mem/wv_p.mem",   r_wv);
        $readmemh("C:/work/llm-fpga/rtl/mem/wo_p.mem",   r_wo);
        $readmemh("C:/work/llm-fpga/rtl/mem/w1_p.mem",   r_w1);
        $readmemh("C:/work/llm-fpga/rtl/mem/w3_p.mem",   r_w3);
        $readmemh("C:/work/llm-fpga/rtl/mem/w2_p.mem",   r_w2);
        $readmemh("C:/work/llm-fpga/rtl/mem/wcls_p.mem", r_wc);
        $readmemh("C:/work/llm-fpga/rtl/mem/wq_mp.mem",   m_wq);
        $readmemh("C:/work/llm-fpga/rtl/mem/wk_mp.mem",   m_wk);
        $readmemh("C:/work/llm-fpga/rtl/mem/wv_mp.mem",   m_wv);
        $readmemh("C:/work/llm-fpga/rtl/mem/wo_mp.mem",   m_wo);
        $readmemh("C:/work/llm-fpga/rtl/mem/w1_mp.mem",   m_w1);
        $readmemh("C:/work/llm-fpga/rtl/mem/w3_mp.mem",   m_w3);
        $readmemh("C:/work/llm-fpga/rtl/mem/w2_mp.mem",   m_w2);
        $readmemh("C:/work/llm-fpga/rtl/mem/wcls_mp.mem", m_wc);
    end

    // ---- word addresses (shifts and adds only, no multipliers) ----
    wire [8:0] ad_a = {layer, 6'b000000} + w_col[5:0];                    // wq wk wv wo
    wire [9:0] ad_1 = ({layer, 7'b0000000} + {layer, 6'b000000})
                      + {w_blk[1:0], w_col[5:0]};                         // w1 w3  (layer*192)
    wire [9:0] l172 = {layer, 7'b0000000} + {layer, 5'b00000}
                      + {layer, 3'b000} + {layer, 2'b00};                 // layer*172
    wire [9:0] ad_2 = l172 + w_col[7:0];                                  // w2
    wire [8:0] ad_c = {w_blk[2:0], w_col[5:0]};                           // wcls

    // ---- in-range check (outside the matrix -> zeros) ----
    reg ok;
    always @* begin
        case (sel)
            3'd0, 3'd1, 3'd2, 3'd3: ok = (w_blk < 1) && (w_col < 64);
            3'd4, 3'd5:             ok = (w_blk < 3) && (w_col < 64);
            3'd6:                   ok = (w_blk < 1) && (w_col < 172);
            3'd7:                   ok = (w_blk < 8) && (w_col < 64);
            default:                ok = 1'b0;
        endcase
    end

    // ---- cycle 1: register the addresses ----
    reg [8:0] s_a, s_c;
    reg [9:0] s_1, s_2;
    reg [2:0] sel_1, sel_2;
    reg       ok_1, ok_2;
    always @(posedge clk) begin
        s_a <= ad_a; s_1 <= ad_1; s_2 <= ad_2; s_c <= ad_c;
        sel_1 <= sel; ok_1 <= ok;
    end

    // ---- cycle 2: block RAM reads (registered outputs) ----
    reg [P*8-1:0] q_wq, q_wk, q_wv, q_wo, q_w1, q_w3, q_w2, q_wc;
    always @(posedge clk) q_wq <= r_wq[s_a];
    always @(posedge clk) q_wk <= r_wk[s_a];
    always @(posedge clk) q_wv <= r_wv[s_a];
    always @(posedge clk) q_wo <= r_wo[s_a];
    always @(posedge clk) q_w1 <= r_w1[s_1];
    always @(posedge clk) q_w3 <= r_w3[s_1];
    always @(posedge clk) q_w2 <= r_w2[s_2];
    always @(posedge clk) q_wc <= r_wc[s_c];
    always @(posedge clk) begin
        sel_2 <= sel_1; ok_2 <= ok_1;
    end

    // ---- cycle 3: pick one matrix ----
    always @(posedge clk) begin
        if (!ok_2) w_data <= {(P*8){1'b0}};
        else begin
            case (sel_2)
                3'd0: w_data <= q_wq;
                3'd1: w_data <= q_wk;
                3'd2: w_data <= q_wv;
                3'd3: w_data <= q_wo;
                3'd4: w_data <= q_w1;
                3'd5: w_data <= q_w3;
                3'd6: w_data <= q_w2;
                3'd7: w_data <= q_wc;
                default: w_data <= {(P*8){1'b0}};
            endcase
        end
    end

    // ---- scale multipliers: combinational read ----
    always @* begin
        case (sel)
            3'd0: m_data = (m_blk < 1) ? m_wq[layer]             : {(P*MW){1'b0}};
            3'd1: m_data = (m_blk < 1) ? m_wk[layer]             : {(P*MW){1'b0}};
            3'd2: m_data = (m_blk < 1) ? m_wv[layer]             : {(P*MW){1'b0}};
            3'd3: m_data = (m_blk < 1) ? m_wo[layer]             : {(P*MW){1'b0}};
            3'd4: m_data = (m_blk < 3) ? m_w1[layer * 3 + m_blk] : {(P*MW){1'b0}};
            3'd5: m_data = (m_blk < 3) ? m_w3[layer * 3 + m_blk] : {(P*MW){1'b0}};
            3'd6: m_data = (m_blk < 1) ? m_w2[layer]             : {(P*MW){1'b0}};
            3'd7: m_data = (m_blk < 8) ? m_wc[m_blk]             : {(P*MW){1'b0}};
            default: m_data = {(P*MW){1'b0}};
        endcase
    end
endmodule