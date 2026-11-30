import os
import numpy as np
from qgate import load_model, MODEL
from int_nl import make_rope_tables, rope_int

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
    hs, seq = cfg["hs"], cfg["seq"]
    cos_t, sin_t = make_rope_tables(hs, seq)
    rng = np.random.RandomState(21)
    cases = [("q", 64, 0, 160000), ("q", 64, 1, 160000), ("q", 64, 37, 160000),
             ("q", 64, 200, 160000), ("q", 64, 511, 160000),
             ("k", 32, 5, 120000), ("k", 32, 128, 120000), ("k", 32, 400, 120000),
             ("big q", 64, 300, 4000000), ("zeros", 64, 10, 0)]
    V, Y, H = [], [], []
    for i, (name, n, pos, amp) in enumerate(cases):
        if amp:
            vec = rng.randint(-amp, amp + 1, n).astype(np.int64)
        else:
            vec = np.zeros(n, dtype=np.int64)
        y = rope_int(vec, pos, hs, cos_t, sin_t)
        H += [n // 2, pos, len(V)]
        V += hexlines(vec, 32)
        Y += hexlines(y, 32)
        print("case %d: %-6s n %d pos %3d  max|in| %d  max|out| %d"
              % (i, name, n, pos, int(np.abs(vec).max()), int(np.abs(y).max())))
    wr("rope_x.mem", V)
    wr("rope_y.mem", Y)
    wr("rope_hdr.mem", hexlines(np.array(H), 32))
    with open(os.path.join(OUT, "rope_params.vh"), "w") as f:
        f.write("`define ROPE_N %d\n`define ROPE_TOTAL %d\n" % (len(cases), len(V)))
    print("ROPE_N", len(cases), "ROPE_TOTAL", len(V))

main()