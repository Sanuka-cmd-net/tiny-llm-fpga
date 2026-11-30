import numpy as np
from qgate import load_model, quantize_all, matvec, forward, softmax, MODEL

FRAC = 12
ONE = 1 << FRAC

def fx(a):
    return np.round(np.asarray(a, dtype=np.float64) * ONE).astype(np.int64)

# ---------- LUTs (hardware ROM / BRAM) ----------
RSQ_LUT = np.zeros(1024, dtype=np.int64)
for t in range(256, 1024):
    RSQ_LUT[t] = int(round(65536.0 / np.sqrt(t)))
EXP_LUT = np.array([int(round(65536.0 * np.exp(-i / 256.0)))
                    for i in range(16 * 256)], dtype=np.int64)
SIG_LUT = np.array([int(round(65536.0 / (1.0 + np.exp(-((i - 512) / 64.0)))))
                    for i in range(1024)], dtype=np.int64)

def make_rope_tables(hs, seq):
    j = np.arange(hs // 2)
    freq = 1.0 / (10000.0 ** (2.0 * j / hs))
    ang = np.outer(np.arange(seq), freq)
    return (np.round(np.cos(ang) * 16384).astype(np.int64),
            np.round(np.sin(ang) * 16384).astype(np.int64))

def rsqrt_q16(ss):
    # ss = value * 2^24 (positive int). returns round(65536 / sqrt(value))
    n = int(ss).bit_length()
    if n % 2:
        n += 1
    sh = n - 10
    t = (ss >> sh) if sh >= 0 else (ss << (-sh))
    e = sh // 2
    base = int(RSQ_LUT[t]) << 12
    return (base >> e) if e >= 0 else (base << (-e))

def rmsnorm_int(x, w12):
    ss = int(np.sum(x * x)) // x.size + 168      # eps 1e-5 in Q24
    r = rsqrt_q16(ss)
    y = (x * r) >> 16
    return (y * w12) >> 12

def rope_int(vec, pos, hs, cos_t, sin_t):
    out = vec.copy()
    for i in range(0, vec.size, 2):
        j = (i % hs) // 2
        c, s = cos_t[pos, j], sin_t[pos, j]
        v0, v1 = vec[i], vec[i + 1]
        out[i] = (v0 * c - v1 * s) >> 14
        out[i + 1] = (v0 * s + v1 * c) >> 14
    return out

def mv(name, l, x_fx, w, qw):
    xf = (x_fx.astype(np.float64) / ONE).astype(np.float32)
    return fx(matvec(name, l, xf, w, qw, "w8a8"))

def forward_int(cfg, w, qw, token, pos, kc, vc, tabs, stats):
    dim, L, H, KVH, hs = cfg["dim"], cfg["L"], cfg["H"], cfg["KVH"], cfg["hs"]
    cos_t, sin_t, ra, rf, rfin = tabs
    kv_mul = H // KVH
    inv_sqrt_hs = int(round(65536.0 / np.sqrt(hs)))
    x = fx(qw["wcls"][0][token].astype(np.float32) * qw["wcls"][1][token])
    for l in range(L):
        xb = rmsnorm_int(x, ra[l])
        q = mv("wq", l, xb, w, qw)
        k = mv("wk", l, xb, w, qw)
        v = mv("wv", l, xb, w, qw)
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
            sc = (K @ qh)                      # Q24
            sc = (sc * inv_sqrt_hs) >> 16      # Q24, divided by sqrt(hs)
            sc = sc >> 16                      # Q8
            d = np.minimum(sc.max() - sc, 16 * 256 - 1)
            p = EXP_LUT[d]                     # Q16
            S = int(p.sum())
            acc = (p[:, None] * V).sum(axis=0)  # Q28
            att_out[h * hs:(h + 1) * hs] = acc // S
        x = x + mv("wo", l, att_out, w, qw)
        xb = rmsnorm_int(x, rf[l])
        h1 = mv("w1", l, xb, w, qw)
        h3 = mv("w3", l, xb, w, qw)
        idx = np.clip((h1 + 8 * ONE + 32) >> 6, 0, 1023)
        silu = (h1 * SIG_LUT[idx]) >> 16
        g = (silu * h3) >> 12
        x = x + mv("w2", l, g, w, qw)
        for name, arr in (("x", x), ("q", q), ("k", k), ("v", v),
                          ("h1", h1), ("g", g)):
            stats[name] = max(stats[name], int(np.abs(arr).max()))
    x = rmsnorm_int(x, rfin)
    return matvec("wcls", None, (x / ONE).astype(np.float32), w, qw, "w8a8")

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    L, seq, kv_dim, hs = cfg["L"], cfg["seq"], cfg["kv_dim"], cfg["hs"]
    cos_t, sin_t = make_rope_tables(hs, seq)
    tabs = (cos_t, sin_t, fx(w["rms_att"]), fx(w["rms_ffn"]), fx(w["rms_final"]))
    stats = {k: 0 for k in ("x", "q", "k", "v", "h1", "g")}
    rng = np.random.RandomState(1234)
    agree = {"w8a8": 0, "int": 0}
    total = 0
    for s_idx in range(8):
        fk = np.zeros((L, seq, kv_dim), np.float32); fv = np.zeros_like(fk)
        ak = np.zeros_like(fk); av = np.zeros_like(fk)
        ik = np.zeros((L, seq, kv_dim), np.int64); iv = np.zeros_like(ik)
        token = 1
        for pos in range(128):
            lf = forward(cfg, w, qw, token, pos, "float", fk, fv)
            la = forward(cfg, w, qw, token, pos, "w8a8", ak, av)
            li = forward_int(cfg, w, qw, token, pos, ik, iv, tabs, stats)
            top = int(np.argmax(lf))
            total += 1
            agree["w8a8"] += int(np.argmax(la) == top)
            agree["int"] += int(np.argmax(li) == top)
            nxt = int(rng.choice(cfg["vocab"], p=softmax(lf.astype(np.float64))))
            if nxt == 1:
                break
            token = nxt
        print("sequence", s_idx + 1, "done", flush=True)
    print("\npositions tested:", total)
    for m in ("w8a8", "int"):
        print(m, "agreement %.2f%%" % (100.0 * agree[m] / total))
    print("max |value| seen (real units):")
    for k, v in stats.items():
        print("  ", k, "%.2f" % (v / ONE))
    # greedy end-to-end check against the float golden tokens
    golden = [int(s) for s in open("golden/tokens_float.txt").read().split()]
    ik = np.zeros((L, seq, kv_dim), np.int64); iv = np.zeros_like(ik)
    token, mism = 1, None
    for pos, g in enumerate(golden):
        li = forward_int(cfg, w, qw, token, pos, ik, iv, tabs, stats)
        nxt = int(np.argmax(li))
        if nxt != g:
            mism = pos
            break
        token = nxt
    print("greedy test: first mismatch at position",
          mism if mism is not None else "none in %d tokens" % len(golden))

if __name__ == "__main__":
    main()