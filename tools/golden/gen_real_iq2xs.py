"""Regenerate tests/golden/real_iq2xs.tsv: for every IQ2_XS tensor in the vendored shards under tests/fixtures/iq2xs/, the SHA-256
of ggml's own dequantize_row_iq2_xs output (little-endian f32), from the pinned llama.cpp.

usage: gen_real_iq2xs.py <reference_binary_cmd> <workdir> [fixtures_dir [out_tsv]]
  (defaults: tests/fixtures/iq2xs, tests/golden/real_iq2xs.tsv; the IQ1_S / IQ1_M / IQ2_S shards:
   tests/fixtures/iqshards tests/golden/real_iqshards.tsv)
  reference_binary_cmd  e.g. "wsl.exe -d Ubuntu-24.04 -- /root/out/gguf_dequant_reference" (tools/golden/gguf_dequant_reference.c)
  workdir               a scratch dir visible to both
"""
import glob, hashlib, os, struct, subprocess, sys


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def rstr(f):
    (n,) = rd(f, "<Q")
    return f.read(n).decode()


def parse(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    (ver,) = rd(f, "<I")
    assert ver == 3
    nt, nkv = rd(f, "<QQ")
    align = 32
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t in sz:
            f.read(sz[t])
        elif t == 8:
            rstr(f)
        elif t == 9:
            (et,) = rd(f, "<I")
            (n,) = rd(f, "<Q")
            for _ in range(n):
                skip(et)
        else:
            raise SystemExit("bad kv type %d" % t)

    for _ in range(nkv):
        k = rstr(f)
        (t,) = rd(f, "<I")
        if k == "general.alignment":
            (align,) = rd(f, "<I")
        else:
            skip(t)
    ts = []
    for _ in range(nt):
        n = rstr(f)
        (nd,) = rd(f, "<I")
        dims = rd(f, "<%dQ" % nd)
        (ty,) = rd(f, "<I")
        (off,) = rd(f, "<Q")
        ts.append((n, dims, ty, off))
    return (f.tell() + align - 1) // align * align, ts


def wp(p, cmd):
    p = p.replace("\\", "/")
    if cmd[0].lower().startswith("wsl") and len(p) > 1 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:]
    return p


TYPES = {17: ("IQ2_XS", 74), 19: ("IQ1_S", 50), 22: ("IQ2_S", 82), 29: ("IQ1_M", 56)}


def main():
    cmd, work = sys.argv[1].split(), os.path.abspath(sys.argv[2])
    fdir = sys.argv[3] if len(sys.argv) > 3 else "tests/fixtures/iq2xs"
    out_tsv = sys.argv[4] if len(sys.argv) > 4 else "tests/golden/real_iq2xs.tsv"
    rows = []
    for path in sorted(glob.glob(fdir + "/*.gguf")):
        name = os.path.basename(path)
        whole = hashlib.sha256(open(path, "rb").read()).hexdigest()
        base, ts = parse(path)
        spec, sel = [], []
        for n, dims, ty, off in ts:
            assert ty in TYPES, (name, n, ty)
            tn, bb = TYPES[ty]
            nel = 1
            for d in dims:
                nel *= d
            assert nel % 256 == 0
            spec.append("%d %d %d %d %d" % (len(sel), ty, base + off, nel // 256 * bb, nel))
            sel.append((n, nel, tn))
        sp = os.path.join(work, "spec.txt")
        open(sp, "w").write("\n".join(spec) + "\n")
        out = os.path.join(work, "out")
        os.makedirs(out, exist_ok=True)
        ap = os.path.abspath(path)
        subprocess.run(cmd + [wp(ap, cmd), wp(sp, cmd), wp(out, cmd)], check=True)
        for i, (n, nel, tn) in enumerate(sel):
            d = open(os.path.join(out, "%d.f32" % i), "rb").read()
            assert len(d) == nel * 4
            rows.append("\t".join([name, whole, n, tn, str(nel), hashlib.sha256(d).hexdigest()]))
    open(out_tsv, "w", newline="\n").write("\n".join(rows) + "\n")
    print(len(rows), "rows")


main()
