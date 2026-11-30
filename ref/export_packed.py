import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from intmodel import make_int_weights, matvec_int

OUT = "rtl/mem"
P = 64
NAMES = ["wq", "wk", "wv", "wo", "w1", "w3", "w2", "wcls"]   # sel 0..7

def hexlines(arr, bits):
    mask = (1 << bits) - 1
    nd = bits // 4
    return [("%0" + str(nd) + "x") % (int(v) & mask)
            for v in np.asarray(arr).reshape(-1)]

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def pack(W, M, L, rows, cols):
    W = np.asarray(W).reshape(L, rows, cols).astype(np.int64)
    M = np.asarray(M).reshape(L, rows).astype(np.int64)
    nb = (rows + P - 1) // P
    Wp = np.zeros((L, nb * P, cols), dtype=np.int64)
    Wp[:, :rows, :] = W
    Mp = np.zeros((L, nb * P), dtype=np.int64)
    Mp[:, :rows] = M
    wl, ml = [], []
    for l in range(L):
        for b in range(nb):
            for c in range(cols):
                v = 0
                for i in range(P):
                    v |= (int(Wp[l, b * P + i, c]) & 0xFF) << (8 * i)
                wl.append("%0128x" % v)
            m = 0
            for k in range(P):
                m |= (int(Mp[l, b * P + k]) & 0x3FFFF) << (18 * k)
            ml.append("%0288x" % m)
    return wl, ml

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    iw = make_int_weights(qw)
    L, d, h = cfg["L"], cfg["dim"], cfg["hidden"]
    kv, v = cfg["kv_dim"], cfg["vocab"]
    shp = {"wq": (L, d, d), "wk": (L, kv, d), "wv": (L, kv, d),
           "wo": (L, d, d), "w1": (L, h, d), "w3": (L, h, d),
           "w2": (L, d, h), "wcls": (1, v, d)}
    W3, M2 = {}, {}
    for name in NAMES:
        Ln, rows, cols = shp[name]
        W3[name] = np.asarray(iw[name][0]).reshape(Ln, rows, cols).astype(np.int64)
        M2[name] = np.asarray(iw[name][1]).reshape(Ln, rows).astype(np.int64)
        wl, ml = pack(W3[name], M2[name], Ln, rows, cols)
        wr(name + "_p.mem", wl)
        wr(name + "_mp.mem", ml)
        print("%-5s words %4d  m-words %3d" % (name, len(wl), len(ml)))

    # test cases: (sel, layer)
    cases = [(0, 0), (0, 4), (1, 2), (2, 3), (3, 1), (4, 0), (4, 4),
             (5, 2), (6, 0), (6, 3), (7, 0)]
    rng = np.random.RandomState(77)
    amps = [60000, 3000, 30000]
    HD, X, Y = [], [], []
    xoff = yoff = 0
    for sel, l in cases:
        name = NAMES[sel]
        Ln, rows, cols = shp[name]
        x = rng.randint(-amps[rng.randint(0, 3)], amps[0] + 1, cols).astype(np.int64)
        x = np.clip(x, -2000000, 2000000)
        y = matvec_int(W3[name][l], M2[name][l], x)
        HD += [sel, l, rows, cols, xoff, yoff]
        X += hexlines(x, 32)
        Y += hexlines(y, 32)
        xoff += cols
        yoff += rows
    wr("wm_hdr.mem", hexlines(np.array(HD), 32))
    wr("wm_x.mem", X)
    wr("wm_y.mem", Y)
    with open(os.path.join(OUT, "wm_params.vh"), "w") as f:
        f.write("`define WM_N %d\n`define WM_X_TOTAL %d\n`define WM_Y_TOTAL %d\n"
                % (len(cases), xoff, yoff))
    print("WM_N", len(cases))

main()