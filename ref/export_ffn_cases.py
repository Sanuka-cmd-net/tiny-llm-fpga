import os
import numpy as np
from int_nl import SIG_LUT, ONE

OUT = "rtl/mem"
N = 172
NCALLS = 24

def hexlines(arr, bits):
    mask = (1 << bits) - 1
    nd = bits // 4
    return [("%0" + str(nd) + "x") % (int(v) & mask)
            for v in np.asarray(arr).reshape(-1)]

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def gate(h1, h3):
    idx = np.clip((h1 + 8 * ONE + 32) >> 6, 0, 1023)
    silu = (h1 * SIG_LUT[idx]) >> 16
    return (silu * h3) >> 12

def main():
    rng = np.random.RandomState(52)
    profiles = [(25000, 20000),     # normal
                (600, 3000),        # small (near zero)
                (60000, 70000)]     # large, exercises idx clipping
    H1, H3, G = [], [], []
    for c in range(NCALLS):
        if c == 0:
            h1 = np.linspace(-45000, 45000, N).astype(np.int64)
            h3 = rng.randint(-30000, 30001, N).astype(np.int64)
            pi = -1
        else:
            pi = rng.randint(0, 3)
            a1, a3 = profiles[pi]
            h1 = rng.randint(-a1, a1 + 1, N).astype(np.int64)
            h3 = rng.randint(-a3, a3 + 1, N).astype(np.int64)
        g = gate(h1, h3)
        H1 += hexlines(h1, 32)
        H3 += hexlines(h3, 32)
        G += hexlines(g, 32)
        if c < 4:
            print("call %d profile %2d  max|h1| %6d  max|g| %8d"
                  % (c, pi, int(np.abs(h1).max()), int(np.abs(g).max())))
    wr("ffn_h1.mem", H1)
    wr("ffn_h3.mem", H3)
    wr("ffn_g.mem", G)
    wr("sig_lut.mem", hexlines(SIG_LUT, 32))
    with open(os.path.join(OUT, "ffn_params.vh"), "w") as f:
        f.write("`define FFN_N %d\n" % NCALLS)
    print("FFN_N", NCALLS)

main()