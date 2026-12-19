"""Golden vectors for the bitsandbytes FP4 and LLM.int8() dequantizers, produced by running bitsandbytes' own
kernels (CPU, the pure-PyTorch default backend) on random stored data. Decode only: nothing here quantizes.

usage: python -I gen_bnb_dequant.py <bitsandbytes checkout root> <out dir>
Needs torch, numpy and packaging. The checkout is bitsandbytes-foundation/bitsandbytes at the commit named in
THIRD-PARTY-NOTICES.md; the script imports it from that path, never from site-packages.

Writes, per case: the stored bytes the kernel reads and the f32 it returns.
  fp4_b64 / fp4_b256: `torch.ops.bitsandbytes.dequantize_4bit(..., "fp4")`, 8232 elements (a ragged last block).
  int8: `torch.ops.bitsandbytes.int8_vectorwise_dequant` (stored int8 weight `CB` and its row stats `SCB`).
"""
import os, random, sys
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import torch
import bitsandbytes
assert os.path.realpath(bitsandbytes.__file__).startswith(os.path.realpath(root)), bitsandbytes.__file__
os.makedirs(out, exist_ok=True)
rng = random.Random(20261219)
torch.manual_seed(20261219)

def f32_bytes(t):
    return t.contiguous().to(torch.float32).numpy().tobytes()

N = 8192 + 40
for bs in (64, 256):
    packed = torch.tensor([rng.getrandbits(8) for _ in range((N + 1) // 2)], dtype=torch.uint8)
    nblk = -(-N // bs)
    # absmax spans small to large positive values, plus one zero block
    absmax = torch.tensor([10 ** rng.uniform(-4, 3) for _ in range(nblk)], dtype=torch.float32)
    absmax[1] = 0.0
    y = torch.ops.bitsandbytes.dequantize_4bit(packed, absmax, bs, "fp4", (N,), torch.float32)
    assert y.dtype == torch.float32 and y.numel() == N
    open(f"{out}/fp4_b{bs}.packed.bin", "wb").write(packed.numpy().tobytes())
    open(f"{out}/fp4_b{bs}.absmax.f32", "wb").write(f32_bytes(absmax))
    open(f"{out}/fp4_b{bs}.out.f32", "wb").write(f32_bytes(y))

R, C = 37, 61
cb = torch.tensor([[rng.randrange(-128, 128) for _ in range(C)] for _ in range(R)], dtype=torch.int8)
scb = torch.tensor([10 ** rng.uniform(-3, 2) for _ in range(R)], dtype=torch.float32)
y = torch.ops.bitsandbytes.int8_vectorwise_dequant(cb, scb)
assert y.dtype == torch.float32 and tuple(y.shape) == (R, C)
open(f"{out}/int8.cb.bin", "wb").write(cb.numpy().tobytes())
open(f"{out}/int8.scb.f32", "wb").write(f32_bytes(scb))
open(f"{out}/int8.out.f32", "wb").write(f32_bytes(y))
print("ok", bitsandbytes.__file__)
