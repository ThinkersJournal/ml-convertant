"""Regenerate the AutoAWQ and AutoGPTQ dequantization goldens (crates/ml-convertant-awq/tests/golden/autoawq_*.bin,
crates/ml-convertant-gptq/tests/golden/autogptq_*.bin).

usage: gen_autoawq_gptq_dequant.py <autoawq packing_utils.py> <auto_gptq qlinear_cuda_old.py> <out_root>
needs: python with torch (CPU is enough) and numpy. Run python with -I.

Provenance (CireSnave: trace every third-party file; THIRD-PARTY-NOTICES.md):
- AutoAWQ 0.2.9 (MIT, github casper-hansen/AutoAWQ, archived), sdist from PyPI, sha256 f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee.
  `awq/utils/packing_utils.py` is IMPORTED and its `dequantize_gemm` is RUN as is (a pure-torch module).
- AutoGPTQ 0.7.1 (MIT, github AutoGPTQ/AutoGPTQ, archived), sdist from PyPI, sha256 5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80.
  `auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py` `QuantLinear.forward`, the pure-torch branch for 4 bits (lines 292-349),
  is TRANSCRIBED below (the class itself needs the package's CUDA imports): same torch calls in the same order. The file's
  sha256 is checked so a changed source is noticed. Sequential groups only (no g_idx), as that branch assumes.
Both are only read at generation time; nothing from them is copied into the repository except the numbers they output.
"""
import hashlib, importlib.util, os, sys
import torch

AWQ_SHA = None  # packing_utils.py is hashed and printed, not pinned: the sdist hash above identifies the release
GPTQ_FILE_SHA = "c2fe306955c023e6d4bc6f290b27785a6922e687b4bb87d67b16e611018ae0d9"


def load(path):
    spec = importlib.util.spec_from_file_location("awq_packing_utils", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gptq_dequant_4bit(qweight, qzeros, scales, group_size):
    """AutoGPTQ 0.7.1 qlinear_cuda_old.py forward(), bits == 4 branch (lines 296-349), without the matmul."""
    bits = 4
    wf = torch.tensor(list(range(0, 32, bits)), dtype=torch.int32).unsqueeze(0)
    zeros = torch.bitwise_right_shift(
        torch.unsqueeze(qzeros, 2).expand(-1, -1, 32 // bits), wf.unsqueeze(0)
    ).to(torch.int8)
    zeros = zeros + 1
    zeros = torch.bitwise_and(zeros, (2**bits) - 1)
    zeros = zeros.reshape(-1, 1, zeros.shape[1] * zeros.shape[2])
    scales = scales.reshape(-1, 1, scales.shape[-1])
    weight = torch.bitwise_right_shift(
        torch.unsqueeze(qweight, 1).expand(-1, 32 // bits, -1), wf.unsqueeze(-1)
    ).to(torch.int8)
    weight = torch.bitwise_and(weight, (2**bits) - 1)
    weight = weight.reshape(-1, group_size, weight.shape[2])
    weight = scales * (weight - zeros)
    return weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])


def write(path, t):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(t.contiguous().numpy().tobytes())


def main():
    awq_py, gptq_py, root = sys.argv[1:4]
    assert hashlib.sha256(open(gptq_py, "rb").read()).hexdigest() == GPTQ_FILE_SHA, "unexpected qlinear_cuda_old.py"
    print("packing_utils.py sha256", hashlib.sha256(open(awq_py, "rb").read()).hexdigest())
    awq = load(awq_py)
    g = torch.Generator().manual_seed(20261217)
    for name, ic, oc, gs in (("g64", 128, 64, 64), ("g128", 256, 64, 128)):
        groups = ic // gs
        # AWQ HF layout: qweight [IC, OC/8], qzeros [IC/g, OC/8], scales [IC/g, OC] f16
        qw = torch.randint(-(2**31), 2**31 - 1, (ic, oc // 8), generator=g, dtype=torch.int32)
        qz = torch.randint(-(2**31), 2**31 - 1, (groups, oc // 8), generator=g, dtype=torch.int32)
        sc = (torch.rand((groups, oc), generator=g) * 0.5 + 0.01).to(torch.float16)
        out = awq.dequantize_gemm(qw, qz, sc, 4, gs)
        assert out.dtype == torch.float16 and out.shape == (ic, oc), (out.dtype, out.shape)
        d = os.path.join(root, "crates/ml-convertant-awq/tests/golden")
        for n, t in (("qweight", qw), ("qzeros", qz), ("scales", sc), ("out", out)):
            write(os.path.join(d, f"autoawq_{name}_{n}.bin"), t)
        # AutoGPTQ layout: qweight [IC/8, OC], qzeros [IC/g, OC/8] (stored minus one), scales [IC/g, OC] f16
        qw = torch.randint(-(2**31), 2**31 - 1, (ic // 8, oc), generator=g, dtype=torch.int32)
        qz = torch.randint(-(2**31), 2**31 - 1, (groups, oc // 8), generator=g, dtype=torch.int32)
        sc = (torch.rand((groups, oc), generator=g) * 0.5 + 0.01).to(torch.float16)
        out = gptq_dequant_4bit(qw, qz, sc, gs)
        assert out.dtype == torch.float16 and out.shape == (ic, oc), (out.dtype, out.shape)
        d = os.path.join(root, "crates/ml-convertant-gptq/tests/golden")
        for n, t in (("qweight", qw), ("qzeros", qz), ("scales", sc), ("out", out)):
            write(os.path.join(d, f"autogptq_{name}_{n}.bin"), t)
    print("done")


main()
