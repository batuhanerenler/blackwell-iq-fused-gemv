#!/usr/bin/env python3
"""Inspect mixed-precision GGUF tensor byte shares, shapes, and FFN up/gate type pairs."""
import argparse
import collections
import struct

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 42: ("Q2_0", 64, 18),
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_val(f, vtype):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.read(sizes[vtype])
    elif vtype == 8:
        read_str(f)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in sizes:
            f.read(sizes[et] * cnt)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"unknown GGUF metadata type {vtype}")


def main():
    ap = argparse.ArgumentParser(description="Inspect mixed-precision GGUF quant distribution.")
    ap.add_argument("model", help="Path to .gguf model file")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        assert f.read(4) == b"GGUF", "Not a GGUF file"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"GGUF v{ver} | tensors={n_tensors} | kv={n_kv}")
        for _ in range(n_kv):
            _ = read_str(f)
            skip_val(f, struct.unpack("<I", f.read(4))[0])

        by_type = collections.defaultdict(lambda: [0, 0, 0])
        shapes_by_type = collections.defaultdict(collections.Counter)
        ffn_up, ffn_gate = {}, {}

        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, _off = struct.unpack("<IQ", f.read(12))
            tname, bsz, tsz = GGML_TYPES.get(tt, (f"T{tt}", 1, 1))
            ne = 1
            for d in dims:
                ne *= d
            nbytes = (ne // bsz) * tsz
            loc = "CPU" if name == "token_embd.weight" else "GPU"
            by_type[(loc, tname)][0] += 1
            by_type[(loc, tname)][1] += ne
            by_type[(loc, tname)][2] += nbytes
            if loc == "GPU" and nd == 2:
                shapes_by_type[tname][dims] += 1
            if ".ffn_up.weight" in name:
                ffn_up[name.split(".")[1]] = tname
            elif ".ffn_gate.weight" in name:
                ffn_gate[name.split(".")[1]] = tname

    tot_gpu_bytes = sum(v[2] for (loc, _), v in by_type.items() if loc == "GPU")
    print(f"\nTotal GPU weight bytes: {tot_gpu_bytes / 1e9:.3f} GB ({tot_gpu_bytes / 1024**3:.3f} GiB)")
    print(f"{'LOC':<4} {'TYPE':<10} {'CNT':>5} {'PARAMS(B)':>10} {'GB':>8} {'%GPU_BYTES':>10}")
    for (loc, tname), (cnt, ne, nb) in sorted(by_type.items(), key=lambda x: -x[1][2]):
        pct = (100.0 * nb / tot_gpu_bytes) if loc == "GPU" else 0.0
        print(f"{loc:<4} {tname:<10} {cnt:>5} {ne / 1e9:>10.3f} {nb / 1e9:>8.3f} {pct:>9.1f}%")

    if ffn_up and ffn_gate:
        pairs = collections.Counter((ffn_up[k], ffn_gate[k]) for k in ffn_up if k in ffn_gate)
        same = sum(c for (a, b), c in pairs.items() if a == b)
        mixed = sum(c for (a, b), c in pairs.items() if a != b)
        print(f"\nFFN up/gate pairs: {len(ffn_up)} layers | same-type={same} | mixed-type={mixed}")
        for (a, b), c in pairs.most_common():
            print(f"  up={a:<8s} gate={b:<8s}: {c}")


if __name__ == "__main__":
    main()
