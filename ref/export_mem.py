import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from int_nl import rmsnorm_int, make_rope_tables, fx, RSQ_LUT, EXP_LUT, SIG_LUT
from intmodel import make_int_weights, matvec_int, R

OUT = "rtl/mem"

def wr(name, arr, bits):
    arr = np.asarray(arr).reshape(-1)
    mask = (1 << bits) - 1
    nd = bits // 4
    with open(os.path.join(OUT, name), "w") as f:
        for v in arr:
            f.write(("%0" + str(nd) + "x\n") % (int(v) & mask))
    print("%-16s %7d entries  %2d bits" % (name, arr.size, bits))

def main():
    os.makedirs(OUT, exist_ok=True)
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    iw = make_int_weights(qw)
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        wr(name + ".mem", iw[name][0], 8)
        wr(name + "_M.mem", iw[name][1], 32)
    wr("wcls.mem", iw["wcls"][0], 8)
    wr("wcls_M.mem", iw["wcls"][1], 32)
    wr("emb_M.mem", iw["emb_M"], 32)
    wr("rms_att.mem", fx(w["rms_att"]), 32)
    wr("rms_ffn.mem", fx(w["rms_ffn"]), 32)
    wr("rms_final.mem", fx(w["rms_final"]), 32)
    wr("rsq_lut.mem", RSQ_LUT, 32)
    wr("exp_lut.mem", EXP_LUT, 32)
    wr("sig_lut.mem", SIG_LUT, 32)
    cos_t, sin_t = make_rope_tables(cfg["hs"], cfg["seq"])
    wr("rope_cos.mem", cos_t, 16)
    wr("rope_sin.mem", sin_t, 16)

    # test vector for the first Verilog unit: token 1, position 0, layer 0
    x = (iw["wcls"][0][1].astype(np.int64) * int(iw["emb_M"][1]) + (1 << (R - 1))) >> R
    xb = rmsnorm_int(x, fx(w["rms_att"])[0])
    q = matvec_int(iw["wq"][0][0], iw["wq"][1][0], xb)
    wr("tv_x_emb.mem", x, 32)
    wr("tv_xb.mem", xb, 32)
    wr("tv_q_raw.mem", q, 32)

    with open(os.path.join(OUT, "params.vh"), "w") as f:
        f.write("localparam DIM = %d;\nlocalparam HIDDEN = %d;\n" % (cfg["dim"], cfg["hidden"]))
        f.write("localparam LAYERS = %d;\nlocalparam HEADS = %d;\n" % (cfg["L"], cfg["H"]))
        f.write("localparam KV_HEADS = %d;\nlocalparam HS = %d;\n" % (cfg["KVH"], cfg["hs"]))
        f.write("localparam KV_DIM = %d;\nlocalparam VOCAB = %d;\n" % (cfg["kv_dim"], cfg["vocab"]))
        f.write("localparam SEQ = %d;\nlocalparam REQ_R = %d;\nlocalparam FRAC = 12;\n" % (cfg["seq"], R))
    print("params.vh written")

main()