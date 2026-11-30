import struct, os
p = "llama2.c/stories260K.bin"
with open(p, "rb") as f:
    dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack("7i", f.read(28))
print("dim", dim, "hidden", hidden, "layers", layers, "heads", heads,
      "kv_heads", kv_heads, "vocab", vocab, "seq", seq)
print("file size bytes", os.path.getsize(p))