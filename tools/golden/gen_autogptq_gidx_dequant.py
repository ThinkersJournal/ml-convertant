"""Regenerate the AutoGPTQ activation-order (g_idx) dequantization golden
(crates/ml-convertant-gptq/tests/golden/autogptq_gidx_*.bin).

usage: gen_autogptq_gidx_dequant.py <auto_gptq qlinear_cuda.py> <out_root>
needs: python with torch (CPU is enough). Run python with -I.

Provenance (CireSnave: trace every third-party file; THIRD-PARTY-NOTICES.md):
- AutoGPTQ 0.7.1 (MIT, github AutoGPTQ/AutoGPTQ, archived), sdist from PyPI, sha256
  5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80.
  `auto_gptq/nn_modules/qlinear/qlinear_cuda.py` `QuantLinear.forward`, the pure-torch branch for 4 bits, is
  TRANSCRIBED below (the class needs the package's CUDA imports): same torch calls in the same order, including
  `scales[g_idx] * (weight - zeros[g_idx])`. The file's sha256 is checked so a changed source is noticed.
  (`qlinear_cuda_old.py`, used by gen_autoawq_gptq_dequant.py, never reads g_idx; this file is the one that does.)
- Difference between the two files, found while writing this: qlinear_cuda.py computes `zeros + 1` on int8 AFTER masking,
  qlinear_cuda_old.py masks AFTER the +1. A stored zero nibble of 15 therefore dequantizes with z = 16 here and z = 0
  there. The golden here keeps stored nibbles in 0..14 so it asks the question both files agree on.
Only read at generation time; nothing from the source is copied into the repository except the numbers it outputs.
"""
import hashlib, os, sys
import torch

GPTQ_CUDA_SHA = "5a6a483784adc7d9ee55e62f6dc4fdaf3a642f56796d2a6b8afea0b2364d751d"


def gptq_dequant_4bit_gidx(qweight, qzeros, scales, g_idx):
    """AutoGPTQ 0.7.1 qlinear_cuda.py forward(), bits == 4 pure-torch branch, without the matmul."""
    bits = 4
    wf = torch.tensor(list(range(0, 32, bits)), dtype=torch.int32).unsqueeze(0)
    zeros = torch.bitwise_right_shift(
        torch.unsqueeze(qzeros, 2).expand(-1, -1, 32 // bits), wf.unsqueeze(0)
    ).to(torch.int8)
    zeros = torch.bitwise_and(zeros, (2**bits) - 1)
    zeros = zeros + 1
    zeros = zeros.reshape(scales.shape)
    weight = torch.bitwise_right_shift(
        torch.unsqueeze(qweight, 1).expand(-1, 32 // bits, -1), wf.unsqueeze(-1)
    ).to(torch.int8)
    weight = torch.bitwise_and(weight, (2**bits) - 1)
    weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
    return scales[g_idx.long()] * (weight - zeros[g_idx.long()])


def pack_nibbles(nib):
    """[R, C] values 0..15 -> [R, C/8] int32, nibble k of word w at bits 4k."""
    r, c = nib.shape
    n = nib.to(torch.int64).reshape(r, c // 8, 8)
    word = torch.zeros((r, c // 8), dtype=torch.int64)
    for k in range(8):
        word |= n[:, :, k] << (4 * k)
    word = torch.where(word >= 2**31, word - 2**32, word)
    return word.to(torch.int32)


def write(path, t):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(t.contiguous().numpy().tobytes())


def main():
    gptq_py, root = sys.argv[1:3]
    assert hashlib.sha256(open(gptq_py, "rb").read()).hexdigest() == GPTQ_CUDA_SHA, "unexpected qlinear_cuda.py"
    g = torch.Generator().manual_seed(20261219)
    d = os.path.join(root, "crates/ml-convertant-gptq/tests/golden")
    for name, ic, oc, gs in (("g64", 128, 64, 64), ("g128", 256, 64, 128)):
        groups = ic // gs
        # AutoGPTQ layout: qweight [IC/8, OC], qzeros [IC/g, OC/8] (stored minus one, nibbles 0..14 here), scales [IC/g, OC] f16
        qw = torch.randint(-(2**31), 2**31 - 1, (ic // 8, oc), generator=g, dtype=torch.int32)
        qz = pack_nibbles(torch.randint(0, 15, (groups, oc), generator=g))
        sc = (torch.rand((groups, oc), generator=g) * 0.5 + 0.01).to(torch.float16)
        # Activation order: row r belongs to group g_idx[r]; each group still has gs rows, in shuffled positions.
        g_idx = (torch.arange(ic, dtype=torch.int32) // gs)[torch.randperm(ic, generator=g)].to(torch.int32)
        out = gptq_dequant_4bit_gidx(qw, qz, sc, g_idx)
        assert out.dtype == torch.float16 and out.shape == (ic, oc), (out.dtype, out.shape)
        assert not torch.equal(g_idx, torch.arange(ic, dtype=torch.int32) // gs), "g_idx came out sequential"
        for n, t in (("qweight", qw), ("qzeros", qz), ("scales", sc), ("g_idx", g_idx), ("out", out)):
            write(os.path.join(d, f"autogptq_gidx_{name}_{n}.bin"), t)
    print("done")


main()
