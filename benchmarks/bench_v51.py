"""v5.1 Interleaved llama-bench (pp5..pp32) & 16K Long-Context PPL Parity Benchmark."""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time


def exe_path(bin_dir: str, name: str) -> str:
    ext = ".exe" if os.name == "nt" else ""
    return os.path.join(bin_dir, name + ext)


def run_bench(bin_dir: str, model: str, label: str, reps: int = 4) -> dict:
    cmd = [
        exe_path(bin_dir, "llama-bench"),
        "-m", model, "-ngl", "99", "-fa", "1",
        "-p", "5,6,8,10,12,15,16,20,24,28,32", "-n", "128", "-r", str(reps), "-o", "json",
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", errors="ignore")
    rows = json.loads(out)
    res = {}
    for r in rows:
        k = f"pp{r['n_prompt']}" if r["n_prompt"] > 0 else f"tg{r['n_gen']}"
        res[k] = r["avg_ts"]
    print(f"[{label}] " + " | ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)
    return res


def run_ppl(bin_dir: str, model: str, ctx: int, chunks: int, batch: int, corpus: str, swa_f16: bool = True):
    env = os.environ.copy()
    if swa_f16:
        env["LLAMA_KV_SWA_F16"] = "1"
    cmd = [
        exe_path(bin_dir, "llama-perplexity"),
        "-m", model, "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-c", str(ctx), "-b", str(batch), "-ub", str(batch),
        "--chunks", str(chunks), "-f", corpus,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, errors="ignore")
    dt = time.time() - t0
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", p.stdout)
    if not m:
        raise RuntimeError(f"llama-perplexity failed:\n{p.stdout[-400:]}")
    return float(m.group(1)), dt


def main():
    ap = argparse.ArgumentParser(description="Interleaved A/B verification for v5.1 100% mmq-few (b=5..32) + 16K PPL parity.")
    ap.add_argument("--base-bin", required=True, help="Directory with baseline (e.g. v5.0) binaries")
    ap.add_argument("--new-bin", required=True, help="Directory with v5.1 binaries")
    ap.add_argument("--model", required=True, help="Path to target GGUF model")
    ap.add_argument("--corpus", required=True, help="Path to text/LaTeX corpus (repeated 4x for 16K PPL)")
    ap.add_argument("--rounds", type=int, default=2, help="Number of interleaved llama-bench rounds")
    args = ap.parse_args()

    print("=== 1. INTERLEAVED llama-bench (baseline vs v5.1) ===", flush=True)
    base_runs, new_runs = [], []
    for r in range(args.rounds):
        base_runs.append(run_bench(args.base_bin, args.model, f"base_r{r}"))
        new_runs.append(run_bench(args.new_bin, args.model, f"v5.1_r{r}"))

    print(f"\n=== llama-bench SUMMARY ({args.rounds}-round interleaved avg) ===", flush=True)
    for k in ["pp5", "pp6", "pp8", "pp10", "pp12", "pp15", "pp16", "pp20", "pp24", "pp28", "pp32", "tg128"]:
        v0 = sum(x[k] for x in base_runs) / args.rounds
        v1 = sum(x[k] for x in new_runs) / args.rounds
        g = 100.0 * (v1 / v0 - 1.0)
        print(f"  {k:5s}: base={v0:7.2f} -> v5.1={v1:7.2f} ({g:+6.2f}%)", flush=True)

    with open(args.corpus, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write((txt + "\n\n") * 4)
        corpus_35k = tf.name

    try:
        print("\n=== 2. PERPLEXITY PARITY (c=512 x 4 chunks) ===", flush=True)
        for bsz in (5, 8, 16, 24, 32):
            p0, t0 = run_ppl(args.base_bin, args.model, 512, 4, bsz, args.corpus)
            p1, t1 = run_ppl(args.new_bin, args.model, 512, 4, bsz, args.corpus)
            print(f"  c=512  b={bsz:2d}: base={p0:.4f} ({t0:.2f}s) | v5.1={p1:.4f} ({t1:.2f}s) | diff={p1 - p0:+.4f}", flush=True)

        print("\n=== 3. LONG-CONTEXT 16K PERPLEXITY PARITY (c=16384 x 2 chunks) ===", flush=True)
        for bsz in (16, 32, 256):
            p0, t0 = run_ppl(args.base_bin, args.model, 16384, 2, bsz, corpus_35k)
            p1, t1 = run_ppl(args.new_bin, args.model, 16384, 2, bsz, corpus_35k)
            print(f"  c=16K  b={bsz:3d}: base={p0:.4f} ({t0:.2f}s) | v5.1={p1:.4f} ({t1:.2f}s) | diff={p1 - p0:+.4f}", flush=True)
    finally:
        if os.path.exists(corpus_35k):
            os.remove(corpus_35k)


if __name__ == "__main__":
    main()
