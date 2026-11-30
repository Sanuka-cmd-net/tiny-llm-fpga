import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from intmodel import make_int_weights, R

OUT = "rtl/mem"
NP = 64         # how many tokens the testbench generates (raise later)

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
    V, D = cfg["vocab"], cfg["dim"]
    Wq_e = np.asarray(iw["wcls"][0]).reshape(V, D).astype(np.int64)
    M = np.asarray(iw["emb_M"]).reshape(V).astype(np.int64)
    emb = (Wq_e * M[:, None] + (1 << (R - 1))) >> R
    wr("emb_x.mem", hexlines(emb, 32))
    print("emb_x.mem  %d entries  max|emb| %d" % (emb.size, int(np.abs(emb).max())))

    ids = [int(s) for s in open("golden/tokens_int.txt").read().split()]
    n = min(NP, len(ids))
    wr("top_tok.mem", hexlines(np.array(ids[:n]), 32))
    with open(os.path.join(OUT, "top_params.vh"), "w") as f:
        f.write("`define TOP_N %d\n" % n)
    print("golden tokens available:", len(ids), " using:", n)
    print("first tokens:", ids[:10])
    print("TOP_N", n)

main()