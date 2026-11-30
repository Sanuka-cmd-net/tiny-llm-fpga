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

def wr(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")

def qclip(v, shift):
    r = (v + (1 << (shift - 1))) >> shift
    r = np.clip(r, -255, 255)
    return r << shift

class KV:
    def __init__(self, layers=5, seq=512):
        self.k = np.zeros((layers, seq, 32), dtype=np.int64)
        self.v = np.zeros((layers, seq, 32), dtype=np.int64)

def step(kv, l, pos, q, k, v):
    kv.k[l, pos] = qclip(k, 9)
    kv.v[l, pos] = qclip(v, 7)
    att = np.zeros(64, dtype=np.int64)
    for h in range(8):
        qh = q[h * 8:(h + 1) * 8]
        kh = h // 2
        K = kv.k[l, :pos + 1, kh * 8:(kh + 1) * 8]
        V = kv.v[l, :pos + 1, kh * 8:(kh + 1) * 8]
        sc = K @ qh
        sc = (sc * INV) >> 16
        sc = sc >> 16
        d = np.minimum(sc.max() - sc, 16 * 256 - 1)
        p = EXP_LUT[d]
        S = int(p.sum())
        acc = (p[:, None] * V).sum(axis=0)
        att[h * 8:(h + 1) * 8] = acc // S
    return att

def main():
    kv = KV()
    rng = np.random.RandomState(41)
    profiles = [(150000, 150000, 30000),   # normal
                (400, 150000, 30000),      # smooth softmax (small q)
                (250000, 200000, 50000)]   # large, exercises clipping
    Q, K, V, Y, H = [], [], [], [], []
    log = []
    ncalls = 0
    for pos in range(48):
        for l in (0, 1):
            pi = rng.randint(0, 3)
            qa, ka, va = profiles[pi]
            q = rng.randint(-qa, qa + 1, 64).astype(np.int64)
            k = rng.randint(-ka, ka + 1, 32).astype(np.int64)
            v = rng.randint(-va, va + 1, 32).astype(np.int64)
            y = step(kv, l, pos, q, k, v)
            H += [l, pos]
            Q += hexlines(q, 32)
            K += hexlines(k, 32)
            V += hexlines(v, 32)
            Y += hexlines(y, 32)
            log.append("CALL %d layer %d pos %d profile %d"
                       % (ncalls, l, pos, pi))
            ncalls += 1
            if pos in (0, 1, 47) and l == 0:
                print("call %d: layer %d pos %2d  max|q| %6d  max|y| %6d"
                      % (ncalls - 1, l, pos, int(np.abs(q).max()), int(np.abs(y).max())))
    wr("unit_q.mem", Q)
    wr("unit_k.mem", K)
    wr("unit_v.mem", V)
    wr("unit_y.mem", Y)
    wr("unit_hdr.mem", hexlines(np.array(H), 32))
    with open(os.path.join(OUT, "unit_params.vh"), "w") as f:
        f.write("`define UNIT_N %d\n" % ncalls)
    with open(os.path.join("ref", "calls_log.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("UNIT_N", ncalls)

main()