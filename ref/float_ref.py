import struct
import numpy as np

MODEL = "llama2.c/stories260K.bin"
TOK = "llama2.c/tok512.bin"
STEPS = 200

def load_model(path):
    with open(path, "rb") as f:
        dim, hidden, L, H, KVH, vocab, seq = struct.unpack("7i", f.read(28))
        shared = vocab > 0
        vocab = abs(vocab)
        data = np.fromfile(f, dtype=np.float32)
    hs = dim // H
    kv_dim = KVH * hs
    pos = [0]
    def take(*shape):
        n = int(np.prod(shape))
        a = data[pos[0]:pos[0] + n].reshape(shape)
        pos[0] += n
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
    take(seq, hs // 2)  # RoPE real table (unused)
    take(seq, hs // 2)  # RoPE imag table (unused)
    w["wcls"] = w["emb"] if shared else take(vocab, dim)
    assert pos[0] == data.size, "file layout mismatch"
    cfg = dict(dim=dim, hidden=hidden, L=L, H=H, KVH=KVH, vocab=vocab,
               seq=seq, hs=hs, kv_dim=kv_dim)
    return cfg, w

def load_tok(path, vocab):
    toks = []
    with open(path, "rb") as f:
        f.read(4)  # max token length
        for _ in range(vocab):
            f.read(4)  # score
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

def main():
    cfg, w = load_model(MODEL)
    toks = load_tok(TOK, cfg["vocab"])
    dim, L, H, KVH, hs = cfg["dim"], cfg["L"], cfg["H"], cfg["KVH"], cfg["hs"]
    kv_dim, seq = cfg["kv_dim"], cfg["seq"]
    kv_mul = H // KVH
    kcache = np.zeros((L, seq, kv_dim), dtype=np.float32)
    vcache = np.zeros((L, seq, kv_dim), dtype=np.float32)

    def forward(token, pos):
        x = w["emb"][token].copy()
        for l in range(L):
            xb = rmsnorm(x, w["rms_att"][l])
            q = (w["wq"][l] @ xb).astype(np.float32)
            k = (w["wk"][l] @ xb).astype(np.float32)
            v = (w["wv"][l] @ xb).astype(np.float32)
            rope(q, pos, hs)
            rope(k, pos, hs)
            kcache[l, pos] = k
            vcache[l, pos] = v
            att_out = np.zeros(dim, dtype=np.float32)
            for h in range(H):
                qh = q[h * hs:(h + 1) * hs]
                kh = h // kv_mul
                K = kcache[l, :pos + 1, kh * hs:(kh + 1) * hs]
                V = vcache[l, :pos + 1, kh * hs:(kh + 1) * hs]
                att = (K @ qh) / np.float32(np.sqrt(hs))
                att = np.exp(att - att.max())
                att = att / att.sum()
                att_out[h * hs:(h + 1) * hs] = att @ V
            x = x + w["wo"][l] @ att_out
            xb = rmsnorm(x, w["rms_ffn"][l])
            hb = w["w1"][l] @ xb
            hb2 = w["w3"][l] @ xb
            hb = hb * (1.0 / (1.0 + np.exp(-hb))) * hb2
            x = x + w["w2"][l] @ hb
        x = rmsnorm(x, w["rms_final"])
        return w["wcls"] @ x

    token, prev = 1, 1
    out = b""
    ids = []
    for pos in range(STEPS):
        logits = forward(token, pos)
        nxt = int(np.argmax(logits))
        if nxt == 1:
            break
        ids.append(nxt)
        out += decode(token, nxt, toks)
        token = nxt
    print(out.decode("utf-8", errors="replace"))
    print("\nfirst 20 token ids:", ids[:20])
    with open("golden/tokens_float.txt", "w") as f:
        f.write("\n".join(map(str, ids)))

main()