import os
import numpy as np
from int_nl import EXP_LUT

OUT = "rtl/mem"
INV = int(round(65536.0 / np.sqrt(8)))      # 23170

def hexlines(arr, bits):
    mask = (1 << bits) - 1
    nd = bits // 4
    return [("%0" + str(nd) + "x") % (int(v) & mask)
            for v in np.asarray(arr).reshape(-1)]

def pack(row):                               # 8 signed 9-bit values -> 72-bit word
    v = 0
    for i, x in enumerate(row):
        v |= (int(x) & 0x1FF) << (9 * i)
    return "%018x" % v

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def attn_head_py(qh, rk, rv):
    K = rk.astype(np.int64) << 9
    V = rv.astype(np.int64) << 7
    sc = K @ qh
    sc = (sc * INV) >> 16
    sc = sc >> 16
    d = np.minimum(sc.max() - sc, 16 * 256 - 1)
    p = EXP_LUT[d]
    S = int(p.sum())
    acc = (p[:, None] * V).sum(axis=0)
    return acc // S

def main():
    rng = np.random.RandomState(31)
    # (n, q amplitude, kind)
    cases = [(1, 150000, "normal"), (2, 150000, "normal"), (17, 150000, "normal"),
             (64, 300, "smooth"), (128, 150000, "normal"), (200, 500, "smooth"),
             (512, 150000, "normal"), (512, 0, "zero q"), (100, 20000, "neg v"),
             (300, 250000, "normal")]
    KW, VW, Q, Y, H = [], [], [], [], []
    for i, (n, amp, kind) in enumerate(cases):
        q = rng.randint(-amp, amp + 1, 8).astype(np.int64) if amp else np.zeros(8, np.int64)
        rk = rng.randint(-255, 256, (n, 8)).astype(np.int64)
        if kind == "neg v":
            rv = rng.randint(-255, 0, (n, 8)).astype(np.int64)
        else:
            rv = rng.randint(-255, 256, (n, 8)).astype(np.int64)
        y = attn_head_py(q, rk, rv)
        H += [n, len(KW)]
        KW += [pack(r) for r in rk]
        VW += [pack(r) for r in rv]
        Q += hexlines(q, 32)
        Y += hexlines(y, 32)
        print("case %d: n %3d %-7s max|q| %6d  max|y| %6d  min y %6d"
              % (i, n, kind, int(np.abs(q).max()), int(np.abs(y).max()), int(y.min())))
    wr("attn_k.mem", KW)
    wr("attn_v.mem", VW)
    wr("attn_q.mem", Q)
    wr("attn_y.mem", Y)
    wr("attn_hdr.mem", hexlines(np.array(H), 32))
    with open(os.path.join(OUT, "attn_params.vh"), "w") as f:
        f.write("`define ATTN_N %d\n`define ATTN_WORDS %d\n" % (len(cases), len(KW)))
    print("ATTN_N", len(cases), "ATTN_WORDS", len(KW))

main()