import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from int_nl import rmsnorm_int, fx, SIG_LUT, ONE
from intmodel import make_int_weights, matvec_int, R

OUT = "rtl/mem"
NPOS = 10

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
    L = cfg["L"]
    rf = fx(w["rms_ffn"])
    golden = [int(s) for s in open("golden/tokens_float.txt").read().split()]
    tokens = [1] + golden
    Wq_e = iw["wcls"][0]

    X, Y, HD = [], [], []
    ncalls = 0
    mx_x = mx_h1 = mx_g = mx_y = 0
    for pos in range(NPOS):
        token = tokens[pos]
        x0 = (Wq_e[token].astype(np.int64) * int(iw["emb_M"][token])
              + (1 << (R - 1))) >> R
        if pos % 2 == 1:
            x0 = x0 * 4
        for l in range(L):
            xb = rmsnorm_int(x0, rf[l])
            h1 = matvec_int(iw["w1"][0][l], iw["w1"][1][l], xb)
            h3 = matvec_int(iw["w3"][0][l], iw["w3"][1][l], xb)
            idx = np.clip((h1 + 8 * ONE + 32) >> 6, 0, 1023)
            silu = (h1 * SIG_LUT[idx]) >> 16
            g = (silu * h3) >> 12
            y = x0 + matvec_int(iw["w2"][0][l], iw["w2"][1][l], g)
            mx_x = max(mx_x, int(np.abs(x0).max()))
            mx_h1 = max(mx_h1, int(np.abs(h1).max()), int(np.abs(h3).max()))
            mx_g = max(mx_g, int(np.abs(g).max()))
            mx_y = max(mx_y, int(np.abs(y).max()))
            X += hexlines(x0, 32)
            Y += hexlines(y, 32)
            HD += [l]
            if ncalls < 4:
                print("call %d: layer %d pos %d  max|h1| %d  max|g| %d  max|y| %d"
                      % (ncalls, l, pos, int(np.abs(h1).max()),
                         int(np.abs(g).max()), int(np.abs(y).max())))
            ncalls += 1
    wr("fh_x.mem", X)
    wr("fh_y.mem", Y)
    wr("fh_hdr.mem", hexlines(np.array(HD), 32))
    with open(os.path.join(OUT, "fh_params.vh"), "w") as f:
        f.write("`define FH_N %d\n" % ncalls)
    print("max x %d  h1/h3 %d  g %d  y %d  (24-bit limit 8388607)"
          % (mx_x, mx_h1, mx_g, mx_y))
    print("FH_N", ncalls)

main()