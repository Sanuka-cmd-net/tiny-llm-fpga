import numpy as np
from qgate import load_model, quantize_all, forward, softmax, MODEL
from int_nl import forward_int, make_rope_tables, fx

class QCache:
    def __init__(self, shape, step_fx, qmax):
        self.a = np.zeros(shape, dtype=np.int64)
        self.step = float(step_fx)
        self.qmax = qmax
        self.clipped = 0
        self.total = 0
    def __setitem__(self, key, val):
        r = np.round(np.asarray(val, dtype=np.float64) / self.step)
        self.clipped += int(np.sum(np.abs(r) > self.qmax))
        self.total += r.size
        self.a[key] = (np.clip(r, -self.qmax, self.qmax) * self.step).astype(np.int64)
    def __getitem__(self, key):
        return self.a[key]

# (name, K step in Q12, K qmax, V step in Q12, V qmax)   step = 4096 * scale
CONFIGS = [
    ("A: K 9-bit 2^-3,  V 9-bit 2^-5 ", 512, 255, 128, 255),
    ("B: K 12-bit 2^-6, V 9-bit 2^-5 ", 64, 2047, 128, 255),
    ("C: K 9-bit 2^-3,  V 12-bit 2^-8", 512, 255, 16, 2047),
]

def main():
    cfg, w = load_model(MODEL)
    qw = quantize_all(w, cfg["L"])
    L, seq, kv_dim, hs = cfg["L"], cfg["seq"], cfg["kv_dim"], cfg["hs"]
    cos_t, sin_t = make_rope_tables(hs, seq)
    tabs = (cos_t, sin_t, fx(w["rms_att"]), fx(w["rms_ffn"]), fx(w["rms_final"]))
    stats = {k: 0 for k in ("x", "q", "k", "v", "h1", "g")}
    rng = np.random.RandomState(1234)
    n = len(CONFIGS)
    agree = [0] * n
    ck, tk, cv, tv = [0] * n, [0] * n, [0] * n, [0] * n
    total = 0
    for s_idx in range(8):
        fk = np.zeros((L, seq, kv_dim), np.float32)
        fv = np.zeros_like(fk)
        caches = [(QCache((L, seq, kv_dim), c[1], c[2]),
                   QCache((L, seq, kv_dim), c[3], c[4])) for c in CONFIGS]
        token = 1
        for pos in range(128):
            lf = forward(cfg, w, qw, token, pos, "float", fk, fv)
            top = int(np.argmax(lf))
            total += 1
            for i, (kc, vc) in enumerate(caches):
                li = forward_int(cfg, w, qw, token, pos, kc, vc, tabs, stats)
                agree[i] += int(np.argmax(li) == top)
            nxt = int(rng.choice(cfg["vocab"], p=softmax(lf.astype(np.float64))))
            if nxt == 1:
                break
            token = nxt
        for i, (kc, vc) in enumerate(caches):
            ck[i] += kc.clipped; tk[i] += kc.total
            cv[i] += vc.clipped; tv[i] += vc.total
        print("sequence", s_idx + 1, "done", flush=True)
    print("\npositions tested:", total, "(reference: no KV quantization = 98.24%)")
    for i, c in enumerate(CONFIGS):
        print(c[0])
        print("   agreement %.2f%%" % (100.0 * agree[i] / total))
        print("   K clipped %.4f%%  V clipped %.4f%%" %
              (100.0 * ck[i] / tk[i], 100.0 * cv[i] / tv[i]))

main()