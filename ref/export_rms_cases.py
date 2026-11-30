import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from int_nl import rmsnorm_int, fx
from intmodel import make_int_weights, R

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
    rng = np.random.RandomState(11)
    ra, rf, rfin = fx(w["rms_att"]), fx(w["rms_ffn"]), fx(w["rms_final"])

    def emb(t):
        return (iw["wcls"][0][t].astype(np.int64) * int(iw["emb_M"][t])
                + (1 << (R - 1))) >> R

    onehot = np.zeros(64, dtype=np.int64)
    onehot[5] = 100000
    cases = [
        ("embed token 1", emb(1), ra[0]),
        ("embed token 7", emb(7), rf[2]),
        ("random +-20000", rng.randint(-20000, 20000, 64).astype(np.int64), rfin),
        ("random +-130000", rng.randint(-130000, 130000, 64).astype(np.int64), ra[4]),
        ("zeros", np.zeros(64, dtype=np.int64), ra[1]),
        ("tiny", rng.randint(-3, 4, 64).astype(np.int64), rf[0]),
        ("one-hot", onehot, ra[3]),
        ("constant 4096", np.full(64, 4096, dtype=np.int64), rfin),
    ]
    X, W, Y = [], [], []
    for i, (name, x, wv) in enumerate(cases):
        y = rmsnorm_int(x.astype(np.int64), wv.astype(np.int64))
        X += hexlines(x, 32)
        W += hexlines(wv, 32)
        Y += hexlines(y, 32)
        print("case %d: %-16s max|x| %d  max|y| %d"
              % (i, name, int(np.abs(x).max()), int(np.abs(y).max())))
    wr("rms_x.mem", X)
    wr("rms_w.mem", W)
    wr("rms_y.mem", Y)
    with open(os.path.join(OUT, "rms_params.vh"), "w") as f:
        f.write("`define RMS_N %d\n" % len(cases))
    print("RMS_N", len(cases))

main()