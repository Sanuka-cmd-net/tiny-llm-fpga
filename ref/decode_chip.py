from intmodel import load_tok, decode

toks = load_tok("llama2.c/tok512.bin", 512)
ids = [int(s) for s in open("golden/tokens_chip.txt").read().split()]
out = b""
prev = 1
for t in ids:
    out += decode(prev, t, toks)
    prev = t
print("tokens:", ids)
print("--- story written by the chip ---")
print(out.decode("utf-8", errors="replace"))