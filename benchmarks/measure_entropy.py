#!/usr/bin/env python3
"""Measure empirical first-order Shannon entropy of quantized GGUF weight blocks."""
import collections, math, struct, sys

if len(sys.argv) < 2:
    print("Usage: python measure_entropy.py <path/to/model.gguf>")
    sys.exit(1)
MODEL = sys.argv[1]
BS = {
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
}

def H(counts):
    tot = sum(counts.values())
    if not tot:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)

with open(MODEL, "rb") as f:
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    def rs():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode()
    def sv(t):
        sz = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
        if t in sz:
            f.read(sz[t])
        elif t == 8:
            rs()
        elif t == 9:
            et, al = struct.unpack("<IQ", f.read(12))
            if et in sz:
                f.read(sz[et] * al)
            else:
                for _ in range(al):
                    sv(et)
    for _ in range(nkv):
        rs()
        sv(struct.unpack("<I", f.read(4))[0])
    tensors = []
    for _ in range(nt):
        name = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        t, off = struct.unpack("<IQ", f.read(12))
        tensors.append((name, dims, t, off))
    pos = f.tell()
    data_start = (pos + 31) & ~31

    seen = collections.Counter()
    print(f"{'TYPE':<9} {'FIELD':<15} {'RAW_BITS':>8} {'ENTROPY':>8} {'FIELD_SAVE':>10} {'BLOCK_SAVE':>10}")
    for name, dims, t, off in tensors:
        if t not in BS or seen[t] >= 1 or "token_embd" in name:
            continue
        seen[t] += 1
        tname, qk, bs = BS[t]
        ne = 1
        for d in dims:
            ne *= d
        nb = min(ne // qk, 16000)
        f.seek(data_start + off)
        raw = f.read(nb * bs)
        if t == 18:  # IQ3_XXS: 2B d + 64B qs (8b idx) + 32B aux (4x(7b ksign + 1b) + 4b scale)
            qs_c = collections.Counter()
            ks_c = collections.Counter()
            sc_c = collections.Counter()
            for i in range(0, len(raw), 98):
                qs_c.update(raw[i+2:i+66])
                for k in range(8):
                    aux32 = struct.unpack_from("<I", raw, i + 66 + 4*k)[0]
                    for m in range(4):
                        ks_c[(aux32 >> (7*m)) & 0x7F] += 1
                    sc_c[aux32 >> 28] += 1
            hq, hk, hs = H(qs_c), H(ks_c), H(sc_c)
            bsave = ((8-hq)*64 + (7-hk)*32 + (4-hs)*8) / (98*8) * 100
            print(f"{tname:<9} {'qs(8b idx)':<15} {8.0:>8.2f} {hq:>8.3f} {(8-hq)/8*100:>9.2f}% {bsave:>9.2f}%")
            print(f"{tname:<9} {'ksign(7b)':<15} {7.0:>8.2f} {hk:>8.3f} {(7-hk)/7*100:>9.2f}%")
            print(f"{tname:<9} {'scale(4b)':<15} {4.0:>8.2f} {hs:>8.3f} {(4-hs)/4*100:>9.2f}%")
        elif t == 21:  # IQ3_S: 2B d + 64B qs + 8B qh + 32B signs + 4B scales = 110B
            idx9 = collections.Counter()
            sgn = collections.Counter()
            sc4 = collections.Counter()
            for i in range(0, len(raw), 110):
                qs = raw[i+2:i+66]
                qh = raw[i+66:i+74]
                sgn.update(raw[i+74:i+106])
                for b in raw[i+106:i+110]:
                    sc4[b & 0xF] += 1
                    sc4[b >> 4] += 1
                for j in range(64):
                    idx9[qs[j] | (((qh[j>>3] >> (j&7)) & 1) << 8)] += 1
            h9, hs, hsc = H(idx9), H(sgn), H(sc4)
            bsave = ((9-h9)*64 + (8-hs)*32 + (4-hsc)*8) / (110*8) * 100
            print(f"{tname:<9} {'q9(9b idx)':<15} {9.0:>8.2f} {h9:>8.3f} {(9-h9)/9*100:>9.2f}% {bsave:>9.2f}%")
            print(f"{tname:<9} {'signs(8b)':<15} {8.0:>8.2f} {hs:>8.3f} {(8-hs)/8*100:>9.2f}%")
            print(f"{tname:<9} {'scale(4b)':<15} {4.0:>8.2f} {hsc:>8.3f} {(4-hsc)/4*100:>9.2f}%")
        elif t == 22:  # IQ2_S: 2B d + 32B qs + 32B signs + 8B qh + 8B scales = 82B
            idx10 = collections.Counter()
            sgn = collections.Counter()
            sc4 = collections.Counter()
            for i in range(0, len(raw), 82):
                qs = raw[i+2:i+34]
                sgn.update(raw[i+34:i+66])
                qh = raw[i+66:i+74]
                for b in raw[i+74:i+82]:
                    sc4[b & 0xF] += 1
                    sc4[b >> 4] += 1
                for j in range(32):
                    idx10[qs[j] | (((qh[j>>2] >> (2*(j&3))) & 3) << 8)] += 1
            h10, hs, hsc = H(idx10), H(sgn), H(sc4)
            bsave = ((10-h10)*32 + (8-hs)*32 + (4-hsc)*16) / (82*8) * 100
            print(f"{tname:<9} {'q10(10b idx)':<15} {10.0:>8.2f} {h10:>8.3f} {(10-h10)/10*100:>9.2f}% {bsave:>9.2f}%")
            print(f"{tname:<9} {'signs(8b)':<15} {8.0:>8.2f} {hs:>8.3f} {(8-hs)/8*100:>9.2f}%")
            print(f"{tname:<9} {'scale(4b)':<15} {4.0:>8.2f} {hsc:>8.3f} {(4-hsc)/4*100:>9.2f}%")
        elif t in (11, 10, 23, 17, 16):
            bc = collections.Counter(raw)
            hb = H(bc)
            print(f"{tname:<9} {'raw bytes':<15} {8.0:>8.2f} {hb:>8.3f} {(8-hb)/8*100:>9.2f}% {(8-hb)/8*100:>9.2f}%")
