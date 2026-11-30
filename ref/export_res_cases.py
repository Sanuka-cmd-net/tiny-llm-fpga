import os
import numpy as np

OUT = "rtl/mem"
N = 64
NCALLS = 20

def hexlines(arr, bits):
    mask = (1 << bits) - 1
    nd = bits // 4
    return [("%0" + str(nd) + "x") % (int(v) & mask)
            for v in np.asarray(arr).reshape(-1)]

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def main():
    rng = np.random.RandomState(63)
    profiles = [(52000, 30000),        # normal
                (500, 800),            # small
                (3000000, 2000000)]    # large (still fits 24 bits)
    X0, Y1, Y2, XE = [], [], [], []
    for c in range(NCALLS):
        pi = rng.randint(0, 3)
        ax, ay = profiles[pi]
        x0 = rng.randint(-ax, ax + 1, N).astype(np.int64)
        y1 = rng.randint(-ay, ay + 1, N).astype(np.int64)
        y2 = rng.randint(-ay, ay + 1, N).astype(np.int64)
        xe = x0 + y1 + y2
        X0 += hexlines(x0, 32)
        Y1 += hexlines(y1, 32)
        Y2 += hexlines(y2, 32)
        XE += hexlines(xe, 32)
        if c < 4:
            print("call %d profile %d  max|x0| %8d  max|xe| %8d"
                  % (c, pi, int(np.abs(x0).max()), int(np.abs(xe).max())))
    wr("res_x0.mem", X0)
    wr("res_y1.mem", Y1)
    wr("res_y2.mem", Y2)
    wr("res_xe.mem", XE)
    with open(os.path.join(OUT, "res_params.vh"), "w") as f:
        f.write("`define RES_N %d\n" % NCALLS)
    print("RES_N", NCALLS)

main()