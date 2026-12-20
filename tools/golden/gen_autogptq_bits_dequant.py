"""Regenerate the AutoGPTQ 2/3/8-bit dequantization goldens (crates/ml-convertant-gptq/tests/golden/autogptq_b{2,3,8}_*.bin).

usage: gen_autogptq_bits_dequant.py <auto_gptq qlinear_cuda.py> <out_root>
needs: python with torch (CPU is enough) and numpy. Run python with -I.

Provenance (CireSnave: trace every third-party file; THIRD-PARTY-NOTICES.md):
- AutoGPTQ 0.7.1 (MIT, github AutoGPTQ/AutoGPTQ, archived), sdist from PyPI, sha256
  5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80.
  `auto_gptq/nn_modules/qlinear/qlinear_cuda.py` `QuantLinear.forward`, the pure-torch branches for bits 2, 3, 8 (4 is in
  gen_autogptq_gidx_dequant.py), are TRANSCRIBED below (the class needs the package's CUDA imports): same torch calls in
  the same order, including `scales[g_idx] * (weight - zeros[g_idx])` and the 3-bit `wf` table. The file's sha256 is checked.
- Stored zero values are kept below `maxq`: this file adds 1 after masking (a stored `maxq` gives `maxq + 1`), while
  qlinear_cuda_old.py masks after the +1; the golden asks only what both agree on.
Only read at generation time; nothing from the source is copied into the repository except the numbers it outputs.
"""
import hashlib, os, sys
import torch

GPTQ_CUDA_SHA = "5a6a483784adc7d9ee55e62f6dc4fdaf3a642f56796d2a6b8afea0b2364d751d"


def wf_for(bits):
    if bits in (2, 4, 8):
        return torch.tensor(list(range(0, 32, bits)), dtype=torch.int32).unsqueeze(0)
    return torch.tensor(
        [
            [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0],
            [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31],
            [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0],
        ],
        dtype=torch.int32,
    ).reshape(1, 3, 12)


def dequant(bits, qweight, qzeros, scales, g_idx):
    """AutoGPTQ 0.7.1 qlinear_cuda.py forward(), pure-torch branch, without the matmul."""
    wf = wf_for(bits)
    if bits in (2, 4, 8):
        zeros = torch.bitwise_right_shift(
            torch.unsqueeze(qzeros, 2).expand(-1, -1, 32 // bits), wf.unsqueeze(0)
        ).to(torch.int16 if bits == 8 else torch.int8)
        zeros = torch.bitwise_and(zeros, (2**bits) - 1)
        zeros = zeros + 1
        zeros = zeros.reshape(scales.shape)
        weight = torch.bitwise_right_shift(
            torch.unsqueeze(qweight, 1).expand(-1, 32 // bits, -1), wf.unsqueeze(-1)
        ).to(torch.int16 if bits == 8 else torch.int8)
        weight = torch.bitwise_and(weight, (2**bits) - 1)
    else:
        zeros = qzeros.reshape(qzeros.shape[0], qzeros.shape[1] // 3, 3, 1).expand(-1, -1, -1, 12)
        zeros = zeros >> wf.unsqueeze(0)
        zeros[:, :, 0, 10] = (zeros[:, :, 0, 10] & 0x3) | ((zeros[:, :, 1, 0] << 2) & 0x4)
        zeros[:, :, 1, 11] = (zeros[:, :, 1, 11] & 0x1) | ((zeros[:, :, 2, 0] << 1) & 0x6)
        zeros = zeros & 0x7
        zeros = torch.cat([zeros[:, :, 0, :11], zeros[:, :, 1, 1:12], zeros[:, :, 2, 1:11]], dim=2)
        zeros = zeros + 1
        zeros = zeros.reshape(scales.shape)
        weight = qweight.reshape(qweight.shape[0] // 3, 3, 1, qweight.shape[1]).expand(-1, -1, 12, -1)
        weight = (weight >> wf.unsqueeze(-1)) & 0x7
        weight[:, 0, 10] = (weight[:, 0, 10] & 0x3) | ((weight[:, 1, 0] << 2) & 0x4)
        weight[:, 1, 11] = (weight[:, 1, 11] & 0x1) | ((weight[:, 2, 0] << 1) & 0x6)
        weight = weight & 0x7
        weight = torch.cat([weight[:, 0, :11], weight[:, 1, 1:12], weight[:, 2, 1:11]], dim=1)
    weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
    return scales[g_idx.long()] * (weight - zeros[g_idx.long()])


def pack_rows(vals, bits):
    """[R, C] values below 2**bits -> [R, C*bits/32] int32: each row a little-endian bit stream (our own packer)."""
    r, c = vals.shape
    assert (c * bits) % 32 == 0
    out = [[0] * (c * bits // 32) for _ in range(r)]
    for i in range(r):
        stream = 0
        for j in range(c):
            stream |= int(vals[i, j]) << (j * bits)
        for w in range(c * bits // 32):
            word = (stream >> (32 * w)) & 0xFFFFFFFF
            out[i][w] = word - 2**32 if word >= 2**31 else word
    return torch.tensor(out, dtype=torch.int32)


def write(path, t):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(t.contiguous().numpy().tobytes())


def main():
    gptq_py, root = sys.argv[1:3]
    assert hashlib.sha256(open(gptq_py, "rb").read()).hexdigest() == GPTQ_CUDA_SHA, "unexpected qlinear_cuda.py"
    g = torch.Generator().manual_seed(20261220)
    d = os.path.join(root, "crates/ml-convertant-gptq/tests/golden")
    ic, oc, gs = 128, 64, 32
    groups = ic // gs
    for bits in (2, 3, 8):
        maxq = 2**bits - 1
        # qweight [IC*bits/32, OC]: any words are a valid column stream; qzeros [G, OC*bits/32] packed, stored values below maxq.
        qw = torch.randint(-(2**31), 2**31 - 1, (ic * bits // 32, oc), generator=g, dtype=torch.int32)
        qz = pack_rows(torch.randint(0, maxq, (groups, oc), generator=g), bits)
        sc = (torch.rand((groups, oc), generator=g) * 0.5 + 0.01).to(torch.float16)
        g_idx = (torch.arange(ic, dtype=torch.int32) // gs)[torch.randperm(ic, generator=g)].to(torch.int32)
        out = dequant(bits, qw, qz, sc, g_idx)
        assert out.shape == (ic, oc), out.shape
        out = out.to(torch.float16)
        assert not torch.equal(g_idx, torch.arange(ic, dtype=torch.int32) // gs)
        for n, t in (("qweight", qw), ("qzeros", qz), ("scales", sc), ("g_idx", g_idx), ("out", out)):
            write(os.path.join(d, f"autogptq_b{bits}_{n}.bin"), t)
    print("done")


main()
