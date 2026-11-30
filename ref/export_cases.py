import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from int_nl import rmsnorm_int, fx
from intmodel import make_int_weights, matvec_int, R

OUT = "rtl/mem"

def hexlines(arr, bits):
    mask = (1 << bits) - 1
    nd = bits // 4
    return [("%0" + str(nd) + "x") % (int(v) & mask)
            for v in np.asarray(arr).reshape(-1)]

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    iw = make_int_weights(qw)
    rng = np.random.RandomState(7)
    x_emb = (iw["wcls"][0][1].astype(np.int64) * int(iw["emb_M"][1])
             + (1 << (R - 1))) >> R
    xb = rmsnorm_int(x_emb, fx(w["rms_att"])[0])
    inputs = {
        "xb": xb,
        "rand64": rng.randint(-20000, 20000, 64).astype(np.int64),
        "rand172": rng.randint(-20000, 20000, 172).astype(np.int64),
        "big64": rng.randint(-130000, 130000, 64).astype(np.int64),
        "zero64": np.zeros(64, dtype=np.int64),
    }
    cases = [("wq", 0, "xb"), ("wk", 0, "xb"), ("wv", 1, "xb"),
             ("wo", 2, "rand64"), ("w1", 0, "xb"), ("w3", 3, "rand64"),
             ("w2", 1, "rand172"), ("wcls", None, "xb"),
             ("wq", 4, "big64"), ("wq", 0, "zero64")]
    W, Mv, X, Y, H = [], [], [], [], []
    for i, (name, layer, inp) in enumerate(cases):
        Wq, M = iw[name]
        if layer is not None:
            Wq, M = Wq[layer], M[layer]
        x = inputs[inp]
        rows, cols = Wq.shape
        assert x.size == cols
        y = matvec_int(Wq, M, x)
        H += [rows, cols, len(W), len(Mv), len(X), len(Y)]
        W += hexlines(Wq, 8)
        Mv += hexlines(M, 32)
        X += hexlines(x, 32)
        Y += hexlines(y, 32)
        print("case %d: %-5s layer %s  rows %d cols %d  max|x| %d"
              % (i, name, layer, rows, cols, int(np.abs(x).max())))
    wr("cases_w.mem", W)
    wr("cases_m.mem", Mv)
    wr("cases_x.mem", X)
    wr("cases_y.mem", Y)
    wr("cases_hdr.mem", hexlines(np.array(H), 32))
    with open(os.path.join(OUT, "cases_params.vh"), "w") as f:
        f.write("`define NCASES %d\n`define W_TOTAL %d\n"
                "`define M_TOTAL %d\n`define X_TOTAL %d\n"
                % (len(cases), len(W), len(Mv), len(X)))
    print("W_TOTAL", len(W), "M_TOTAL", len(Mv), "X_TOTAL", len(X))

main()