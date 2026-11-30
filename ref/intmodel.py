import struct
import numpy as np
from qgate import load_model, quantize_all, forward, softmax, MODEL
from int_nl import (rmsnorm_int, rope_int, make_rope_tables, fx,
                    EXP_LUT, SIG_LUT, ONE)

R = 20
TOK = "llama2.c/tok512.bin"
STAT = {"M": 0, "accM": 0}

class QCache:
    # integer-only: store round(val / 2^shift) clipped to +-qmax
    def __init__(self, shape, shift, qmax):
        self.a = np.zeros(shape, dtype=np.int64)
        self.shift = shift
        self.qmax = qmax
    def __setitem__(self, key, val):
        v = np.asarray(val, dtype=np.int64)
        r = (v + (1 << (self.shift - 1))) >> self.shift
        r = np.clip(r, -self.qmax, self.qmax)
        self.a[key] = r << self.shift
    def __getitem__(self, key):
        return self.a[key]

def make_int_weights(qw):
    iw = {}
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        Wq, Ws = qw[name]
        iw[name] = (Wq, np.round(Ws.astype(np.float64) * (1 << R)).astype(np.int64))
    Wq, Ws = qw["wcls"]
    iw["wcls"] = (Wq, np.round(Ws.astype(np.float64) * (1 << R)).astype(np.int64))
    iw["emb_M"] = np.round(Ws.astype(np.float64) * ONE * (1 << R)).astype(np.int64)
    return iw

def matvec_int(Wq, M, x_fx):
    m = int(np.abs(x_fx).max())
    s = max(m.bit_length() - 7, 0)
    xq = ((x_fx + (1 << (s - 1))) >> s) if s > 0 else x_fx
    xq = np.clip(xq, -127, 127)
    acc = Wq.astype(np.int64) @ xq
    prod = acc * M
    STAT["M"] = max(STAT["M"], int(M.max()))
    STAT["accM"] = max(STAT["accM"], int(np.abs(prod).max()))
    sh = R - s
    return (prod + (1 << (sh - 1))) >> sh

def forward_int2(cfg, iw, rms, tabs, token, pos, kc, vc, trace=None):
    dim, L, H, KVH, hs = cfg["dim"], cfg["L"], cfg["H"], cfg["KVH"], cfg["hs"]
    cos_t, sin_t = tabs
    ra, rf, rfin = rms
    kv_mul = H // KVH
    inv_sqrt_hs = int(round(65536.0 / np.sqrt(hs)))
    Wq_e = iw["wcls"][0]
    x = (Wq_e[token].astype(np.int64) * int(iw["emb_M"][token]) + (1 << (R - 1))) >> R
    for l in range(L):
        xb = rmsnorm_int(x, ra[l])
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
        x = x + matvec_int(iw["wo"][0][l], iw["wo"][1][l], att_out)
        xb = rmsnorm_int(x, rf[l])
        h1 = matvec_int(iw["w1"][0][l], iw["w1"][1][l], xb)
        h3 = matvec_int(iw["w3"][0][l], iw["w3"][1][l], xb)
        idx = np.clip((h1 + 8 * ONE + 32) >> 6, 0, 1023)
        silu = (h1 * SIG_LUT[idx]) >> 16
        g = (silu * h3) >> 12
        x = x + matvec_int(iw["w2"][0][l], iw["w2"][1][l], g)
        if trace is not None:
            trace.append(x.copy())
    x = rmsnorm_int(x, rfin)
    return matvec_int(Wq_e, iw["wcls"][1], x)

def load_tok(path, vocab):
    toks = []
    with open(path, "rb") as f:
        f.read(4)
        for _ in range(vocab):
            f.read(4)
            n = struct.unpack("i", f.read(4))[0]
            toks.append(f.read(n))
    return toks

def decode(prev, tok, toks):
    piece = toks[tok]
    if prev == 1 and piece.startswith(b" "):
        piece = piece[1:]
    if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
        return bytes([int(piece[3:5], 16)])
    return piece

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    iw = make_int_weights(qw)
    L, seq, kv_dim, hs = cfg["L"], cfg["seq"], cfg["kv_dim"], cfg["hs"]
    tabs = make_rope_tables(hs, seq)
    rms = (fx(w["rms_att"]), fx(w["rms_ffn"]), fx(w["rms_final"]))
    shape = (L, seq, kv_dim)
    K_SHIFT, V_SHIFT, QMAX = 9, 7, 255        # K step 2^-3, V step 2^-5 (Q12)

    rng = np.random.RandomState(1234)
    agree, total = 0, 0
    for s_idx in range(8):
        fk = np.zeros(shape, np.float32)
        fv = np.zeros_like(fk)
        kc = QCache(shape, K_SHIFT, QMAX)
        vc = QCache(shape, V_SHIFT, QMAX)
        token = 1
        for pos in range(128):
            lf = forward(cfg, w, qw, token, pos, "float", fk, fv)
            li = forward_int2(cfg, iw, rms, tabs, token, pos, kc, vc)
            top = int(np.argmax(lf))
            total += 1
            agree += int(np.argmax(li) == top)
            nxt = int(rng.choice(cfg["vocab"], p=softmax(lf.astype(np.float64))))
            if nxt == 1:
                break
            token = nxt
        print("sequence", s_idx + 1, "done", flush=True)
    print("\nFULLY INTEGER model agreement: %.2f%% over %d positions (day 5 A = 97.17%%)"
          % (100.0 * agree / total, total))
    print("max M = %d (%d bits) ; max |acc*M| = %d (%d bits incl. sign)"
          % (STAT["M"], int(STAT["M"]).bit_length(),
             STAT["accM"], int(STAT["accM"]).bit_length() + 1))

    toks = load_tok(TOK, cfg["vocab"])
    golden = [int(s) for s in open("golden/tokens_float.txt").read().split()]
    kc = QCache(shape, K_SHIFT, QMAX)
    vc = QCache(shape, V_SHIFT, QMAX)
    token, out, ids, dump = 1, b"", [], []
    for pos in range(200):
        tr = []
        li = forward_int2(cfg, iw, rms, tabs, token, pos, kc, vc, tr)
        nxt = int(np.argmax(li))
        if pos < 24:
            dump.append((pos, token, nxt, tr))
        if nxt == 1:
            break
        ids.append(nxt)
        out += decode(token, nxt, toks)
        token = nxt
    print("\n--- story written by the integer-only model ---")
    print(out.decode("utf-8", errors="replace"))
    mism = next((i for i, (a, b) in enumerate(zip(ids, golden)) if a != b), None)
    print("\ngreedy vs float golden: first mismatch at",
          mism if mism is not None else "none in %d tokens" % min(len(ids), len(golden)))
    with open("golden/int_trace.txt", "w") as f:
        for pos, tin, tout, tr in dump:
            f.write("pos %d token_in %d token_out %d\n" % (pos, tin, tout))
            for l, vec in enumerate(tr):
                f.write("L%d " % l + " ".join(str(int(v)) for v in vec) + "\n")
    with open("golden/tokens_int.txt", "w") as f:
        f.write("\n".join(map(str, ids)))
    print("saved golden/int_trace.txt and golden/tokens_int.txt")

if __name__ == "__main__":
    main()