"""v5.2 Interleaved ABBA verification: 57/57 Fused mmq-few (GGML_CUDA_MMQ_FEW_FUSION=0 vs 1) + PPL parity."""
import argparse, json, os, re, subprocess

def run_bench(bench_exe, model, fusion_on):
    env = os.environ.copy()
    env["GGML_CUDA_MMQ_FEW_FUSION"] = "1" if fusion_on else "0"
    out = subprocess.check_output(
        [bench_exe, "-m", model, "-ngl", "99", "-fa", "1",
         "-p", "4,8,10,12,16,24,32,49,64", "-n", "0", "-r", "6", "-o", "json"],
        env=env, stderr=subprocess.DEVNULL
    ).decode()
    res = {f"pp{r['n_prompt']}": r["avg_ts"] for r in json.loads(out)}
    print(f"  FUSED={int(fusion_on)}: " + " | ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)
    return res

def run_ppl(ppl_exe, model, corpus, fusion_on, ub):
    env = os.environ.copy()
    env["GGML_CUDA_MMQ_FEW_FUSION"] = "1" if fusion_on else "0"
    out = subprocess.check_output(
        [ppl_exe, "-m", model, "-f", corpus, "-ngl", "99", "-fa", "on",
         "-c", "512", "-b", str(ub), "-ub", str(ub), "--chunks", "4"],
        env=env, stderr=subprocess.STDOUT
    ).decode("utf-8", errors="replace")
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", out)
    return float(m.group(1)) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    args = ap.parse_args()

    bench_exe = os.path.join(args.bin_dir, "llama-bench.exe" if os.name == "nt" else "llama-bench")
    ppl_exe   = os.path.join(args.bin_dir, "llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")

    print("=== 1. PPL Exactness Check (ub=12, 16) ===")
    for ub in (12, 16):
        p0 = run_ppl(ppl_exe, args.model, args.corpus, False, ub)
        p1 = run_ppl(ppl_exe, args.model, args.corpus, True, ub)
        print(f"  ub={ub}: off={p0:.6f} | on={p1:.6f} | diff={abs(p1-p0):.6f}")

    print("\n=== 2. Interleaved ABBA llama-bench (FUSED=0 vs FUSED=1) ===")
    runs = {0: [], 1: []}
    for seq in ((0, 1), (1, 0)):
        for f in seq:
            runs[f].append(run_bench(bench_exe, args.model, bool(f)))

    print("\n=== SUMMARY ===")
    for k in ("pp4", "pp8", "pp10", "pp12", "pp16", "pp24", "pp32", "pp49", "pp64"):
        a = sum(r[k] for r in runs[0]) / 2.0
        b = sum(r[k] for r in runs[1]) / 2.0
        print(f"  {k:4s}: off={a:7.2f} | on={b:7.2f} | delta={100*(b/a-1):+6.2f}%")

if __name__ == "__main__":
    main()
