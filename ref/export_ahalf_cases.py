import os
import numpy as np
from qgate import load_model, quantize_all, MODEL
from int_nl import rmsnorm_int, rope_int, make_rope_tables, fx, EXP_LUT
from intmodel import make_int_weights, matvec_int, QCache, R

OUT = "rtl/mem"
NPOS = 12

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
    dim, H, KVH, hs = cfg["dim"], cfg["H"], cfg["KVH"], cfg["hs"]
    L, seq, kv_dim = cfg["L"], cfg["seq"], cfg["kv_dim"]
    cos_t, sin_t = make_rope_tables(hs, seq)
    ra = fx(w["rms_att"])
    inv_sqrt_hs = int(round(65536.0 / np.sqrt(hs)))
    kv_mul = H // KVH
    shape = (L, seq, kv_dim)
    kc = QCache(shape, 9, 255)
    vc = QCache(shape, 7, 255)
    golden = [int(s) for s in open("golden/tokens_float.txt").read().split()]
    tokens = [1] + golden
    Wq_e = iw["wcls"][0]

    X, Y, HD = [], [], []
    ncalls = 0
    mx_in = 0
    mx_out = 0
    for pos in range(NPOS):
        token = tokens[pos]
        x0 = (Wq_e[token].astype(np.int64) * int(iw["emb_M"][token])
              + (1 << (R - 1))) >> R
        mx_in = max(mx_in, int(np.abs(x0).max()))
        for l in (0, 1):
            xb = rmsnorm_int(x0, ra[l])
            q = matvec_int(iw["wq"][0][l], iw["wq"][1][l], xb)
            k = matvec_int(iw["wk"][0][l], iw["wk"][1][l], xb)
            v = matvec_int(iw["wv"][0][l], iw["wv"][1][l], xb)
            q = rope_int(q, pos, hs, cos_t, sin_t)
            k = rope_int(k, pos, hs, cos_t, sin_t)
            kc[l, pos] = k
            vc[l, pos] = v
            att_out = np.zeros(dim, dtype=np.int64)
            for h in range(H):
                qh = q[h * hs:(h + 1) * hs]
                kh = h // kv_mul
                K = kc[l, :pos + 1, kh * hs:(kh + 1) * hs]
                V = vc[l, :pos + 1, kh * hs:(kh + 1) * hs]
                sc = (K @ qh)
                sc = (sc * inv_sqrt_hs) >> 16
                sc = sc >> 16
                d = np.minimum(sc.max() - sc, 16 * 256 - 1)
                p = EXP_LUT[d]
                S = int(p.sum())
                acc = (p[:, None] * V).sum(axis=0)
                att_out[h * hs:(h + 1) * hs] = acc // S
            y = x0 + matvec_int(iw["wo"][0][l], iw["wo"][1][l], att_out)
            mx_out = max(mx_out, int(np.abs(y).max()))
            X += hexlines(x0, 32)
            Y += hexlines(y, 32)
            HD += [l, pos]
            ncalls += 1
            if ncalls <= 4:
                print("call %d: layer %d pos %d token %d  max|x| %d  max|y| %d"
                      % (ncalls - 1, l, pos, token, int(np.abs(x0).max()),
                         int(np.abs(y).max())))
    wr("ah_x.mem", X)
    wr("ah_y.mem", Y)
    wr("ah_hdr.mem", hexlines(np.array(HD), 32))
    with open(os.path.join(OUT, "ah_params.vh"), "w") as f:
        f.write("`define AH_N %d\n" % ncalls)
    print("max|x in| %d  max|y out| %d (24-bit limit 8388607)" % (mx_in, mx_out))
    print("AH_N", ncalls)

main()