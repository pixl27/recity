"""Offline DecorationBlend export regression (owner-supplied guest containers and Windows SDK).

Run with --help. The old translator on dense signature rows supplies an independent
reference for the entire shader body, including the four SSA values of each EXP.
"""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
from collections import Counter


def word(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def dense_reference(guest, rows):
    data = bytearray(guest.read_bytes())
    assert data[:4] == b"DXBC", guest
    chunks = struct.unpack_from(f"<{word(data, 28)}I", data, 32)
    sig = next(at for at in chunks if data[at:at + 4] == b"OSG1") + 8
    assert word(data, sig) == len(rows), guest
    for ordinal, row in enumerate(rows):
        at = sig + word(data, sig + 4) + 32 * ordinal
        # D3D_NAME_TARGET, semantic index, and register. The native EXPs and
        # their operands stay exactly as captured. larp reconstructs host PSV0.
        assert (word(data, at + 12), word(data, at + 8), word(data, at + 20)) == (64, row, row)
        struct.pack_into("<I", data, at + 8, ordinal)
        struct.pack_into("<I", data, at + 20, ordinal)
    return data


def translate(exe, guests, out, wave, args):
    out.mkdir(parents=True)
    env = dict(os.environ, LARP_EMIT_DUMP=str(out), LARP_HOST_MAX_WAVE=str(wave),
               LARP_DXIL=str(args.dxc.with_name("dxil.dll")),
               LARP_SHADER_REPLACE=str(args.replacements))
    log = subprocess.run([exe, "translate", "--list", "--validate", "--jobs", "8", guests],
                         env=env, capture_output=True, check=True)
    (out / "translation.log").write_bytes(log.stdout + log.stderr)
    assert b"16 emitted of 16 vertex and pixel programs; 16 validated" in log.stdout, out
    assert len(list(out.glob("*.dxil"))) == 16, out


def disassemble(dxc, shader):
    dump = subprocess.check_output([dxc, "-dumpbin", shader], text=True)
    (shader.with_suffix(".dxil.txt")).write_text(dump, encoding="utf-8")
    body = re.search(r"^define void @main\(\) \{.*?^\}", dump, re.M | re.S).group()
    sig = re.findall(r"^; SV_Target\s+(\d+)\s+xyzw\s+(\d+)\s+TARGET\s+float\s+(xyzw)[ \t]*$",
                     dump, re.M)
    return body, [(int(semantic), int(row)) for semantic, row, _ in sig]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "fixed", "guests", "dxc", "replacements", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    for name in vars(args):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    original, dense = (args.output / name for name in ("original", "dense"))
    original.mkdir()
    dense.mkdir()
    permutations = []
    for mask in range(16):
        stem = "PS_DecorationBlend_" + (f"{mask:04b}_" if mask != 15 else "") + "ff00f5de"
        guest = args.guests / (stem + ".cdxil")
        rows = [0] + [i + 1 for i in range(4) if mask & (1 << i)]
        (original / guest.name).write_bytes(guest.read_bytes())
        (dense / guest.name).write_bytes(dense_reference(guest, rows))
        permutations.append((stem, rows))

    report = ["mode\tguest\trows\tstores\tstock_bytes\tfixed_bytes\tstock_identical"]
    for wave in (32, 64):
        runs = {}
        for label, exe, guests in (("stock", args.stock, original), ("fixed", args.fixed, original),
                                   ("reference", args.stock, dense)):
            out = args.output / f"wave{wave}" / label
            translate(exe, guests, out, wave, args)
            runs[label] = out
        for stem, rows in permutations:
            files = {}
            for label, out in runs.items():
                files[label], = out.glob(f"*{stem}_cdxil*.dxil")
            body, signature = disassemble(args.dxc, files["fixed"])
            reference, dense_signature = disassemble(args.dxc, files["reference"])
            assert signature == list(zip(rows, rows)), (wave, stem, signature)
            assert dense_signature == [(i, i) for i in range(len(rows))]
            assert body == reference, (wave, stem, "different instructions or exported values")
            stores = re.findall(r"call void @dx\.op\.storeOutput\.f32\(i32 5, i32 (\d+), i32 0, i8 (\d+),", body)
            assert Counter((int(i), int(c)) for i, c in stores) == Counter(
                (i, c) for i in range(len(rows)) for c in range(4)), (wave, stem, stores)
            after = files["fixed"].read_bytes()
            before = files["stock"].read_bytes()
            assert (after == before) == (rows == list(range(len(rows)))), (wave, stem)
            if wave == 64:
                wave32, = (args.output / "wave32/fixed").glob(f"*{stem}_cdxil*.dxil")
                assert after == wave32.read_bytes(), stem
            report.append(f"{wave}\t{stem}\t{rows}\t{len(stores)}\t{len(before)}\t{len(after)}\t{before == after}")
    (args.output / "results.tsv").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("All 16 permutations matched the reference body and every RGBA store in both wave modes.")


if __name__ == "__main__":
    main()
