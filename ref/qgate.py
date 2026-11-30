import struct
import numpy as np

MODEL = "llama2.c/stories260K.bin"
STATS = {"maxacc": 0}

def load_model(path):
    with open(path, "rb") as f:
        dim, hidden, L, H, KVH, vocab, seq = struct.unpack("7i", f.read(28))
        vocab = abs(vocab)
        data = np.fromfile(f, dtype=np.float32)
    hs = dim // H
    kv_dim = KVH * hs
    p = [0]
    def take(*shape):
        n = int(np.prod(shape))
        a = data[p[0]:p[0] + n].reshape(shape)
        p[0] += n
        return a
    w = {}
    w["emb"] = take(vocab, dim)
    w["rms_att"] = take(L, dim)
    w["wq"] = take(L, dim, dim)
    w["wk"] = take(L, kv_dim, dim)
    w["wv"] = take(L, kv_dim, dim)
    w["wo"] = take(L, dim, dim)
    w["rms_ffn"] = take(L, dim)
    w["w1"] = take(L, hidden, dim)
    w["w2"] = take(L, dim, hidden)
    w["w3"] = take(L, hidden, dim)
    w["rms_final"] = take(dim)
    take(seq, hs // 2)
    take(seq, hs // 2)
    assert p[0] == data.size
    w["wcls"] = w["emb"]
    cfg = dict(dim=dim, hidden=hidden, L=L, H=H, KVH=KVH, vocab=vocab,
               seq=seq, hs=hs, kv_dim=kv_dim)
    return cfg, w

def quant_rows(W):
    s = np.abs(W).max(axis=1) / 127.0
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    q = np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8)
    return q, s

def quantize_all(w, L):
    qw = {}
    for name in ["wq", "wk", "wv", "wo", "w1", "w2", "w3"]:
        qs = [quant_rows(w[name][l]) for l in range(L)]
        qw[name] = (np.stack([a for a, _ in qs]), np.stack([b for _, b in qs]))
    qw["wcls"] = quant_rows(w["wcls"])
    return qw

def matvec(name, l, x, w, qw, mode):
    if mode == "float":
        W = w[name] if l is None else w[name][l]
        return W @ x
    Wq, Ws = qw[name]
    if l is not None:
        Wq, Ws = Wq[l], Ws[l]
    if mode == "w8":
        return (Wq.astype(np.float32) @ x) * Ws
    m = np.abs(x).max()
    xs = np.float32(m / 127.0) if m > 0 else np.float32(1.0)
    xq = np.clip(np.round(x / xs), -127, 127).astype(np.int32)
    acc = Wq.astype(np.int32) @ xq
    STATS["maxacc"] = max(STATS["maxacc"], int(np.abs(acc).max()))
    return acc.astype(np.float32) * (Ws * xs)

def rmsnorm(x, weight):
    ss = np.float32(np.mean(x * x) + np.float32(1e-5))
    return weight * (x * np.float32(1.0 / np.sqrt(ss)))

def rope(vec, pos, hs):
    for i in range(0, vec.size, 2):
        head_dim = i % hs
        freq = 1.0 / (10000.0 ** (head_dim / hs))
        val = pos * freq
        c, s = np.cos(val), np.sin(val)
        v0, v1 = float(vec[i]), float(vec[i + 1])
        vec[i] = v0 * c - v1 * s
        vec[i + 1] = v0 * s + v1 * c

def forward(cfg, w, qw, token, pos, mode, kc, vc):
    dim, L, H, KVH, hs = cfg["dim"], cfg["L"], cfg["H"], cfg["KVH"], cfg["hs"]
    kv_mul = H // KVH
    if mode == "float":
        x = w["emb"][token].copy()
    else:
        x = qw["wcls"][0][token].astype(np.float32) * qw["wcls"][1][token]
    for l in range(L):
        xb = rmsnorm(x, w["rms_att"][l])
        q = matvec("wq", l, xb, w, qw, mode).astype(np.float32)
        k = matvec("wk", l, xb, w, qw, mode).astype(np.float32)
        v = matvec("wv", l, xb, w, qw, mode).astype(np.float32)
        rope(q, pos, hs)
        rope(k, pos, hs)
        kc[l, pos] = k
        vc[l, pos] = v
        att_out = np.zeros(dim, dtype=np.float32)
        for h in range(H):
            qh = q[h * hs:(h + 1) * hs]
            kh = h // kv_mul
            K = kc[l, :pos + 1, kh * hs:(kh + 1) * hs]
            V = vc[l, :pos + 1, kh * hs:(kh + 1) * hs]
            att = (K @ qh) / np.float32(np.sqrt(hs))
            att = np.exp(att - att.max())
            att = att / att.sum()
            att_out[h * hs:(h + 1) * hs] = att @ V
        x = x + matvec("wo", l, att_out, w, qw, mode)
        xb = rmsnorm(x, w["rms_ffn"][l])
        hb = matvec("w1", l, xb, w, qw, mode)
        hb2 = matvec("w3", l, xb, w, qw, mode)
        hb = hb * (1.0 / (1.0 + np.exp(-hb))) * hb2
        x = x + matvec("w2", l, hb, w, qw, mode)
    x = rmsnorm(x, w["rms_final"])
    return matvec("wcls", None, x, w, qw, mode)

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    rng = np.random.RandomState(1234)
    N_SEQ, N_TOK = 8, 128
    modes = ["float", "w8", "w8a8"]
    agree = {"w8": 0, "w8a8": 0}
    err = {"w8": 0.0, "w8a8": 0.0}
    total = 0
    for s_idx in range(N_SEQ):
        caches = {m: (np.zeros((cfg["L"], cfg["seq"], cfg["kv_dim"]), np.float32),
                      np.zeros((cfg["L"], cfg["seq"], cfg["kv_dim"]), np.float32))
                  for m in modes}
        token = 1
        for pos in range(N_TOK):
            logits = {m: forward(cfg, w, qw, token, pos, m, *caches[m]) for m in modes}
            top = int(np.argmax(logits["float"]))
            total += 1
            for m in ("w8", "w8a8"):
                agree[m] += int(np.argmax(logits[m]) == top)
                err[m] += float(np.abs(logits[m] - logits["float"]).mean())
            nxt = int(rng.choice(cfg["vocab"], p=softmax(logits["float"].astype(np.float64))))
            if nxt == 1:
                break
            token = nxt
        print("sequence", s_idx + 1, "done", flush=True)
    print("\npositions tested:", total)
    for m in ("w8", "w8a8"):
        print(m, "agreement %.2f%%" % (100.0 * agree[m] / total),
              "| mean abs logit error %.4f" % (err[m] / total))
    print("max |int32 accumulator| seen in w8a8:", STATS["maxacc"])

if __name__ == "__main__":
    main()