#!/usr/bin/env python3
"""Verify zero numerical drift between stock and custom Blackwell ggml-cuda binaries.

Checks:
1. Perplexity across batch sizes b = 1, 2, 3, 4, 6, 8 (exercises all single-token & multi-token MMVQ/mixed paths)
2. Perplexity at b = 256 (exercises prefill MMQ/FlashAttention path)
3. Live llama-server deterministic greedy generation (temp=0, seed=42) + ngram-mod code edit
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def run_ppl(bin_dir, model, text_file, label, b):
    exe = os.path.join(bin_dir, "llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    cmd = [
        exe, "-m", model, "-f", text_file,
        "-ngl", "99", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
        "-c", "256", "--chunks", "2", "-b", str(b), "-ub", str(b),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    ppl_lines = [l for l in out.splitlines() if "Final estimate: PPL =" in l]
    spd_lines = [l for l in out.splitlines() if "seconds per pass" in l]
    if p.returncode != 0 or not ppl_lines:
        print(f"[{label}] FAILED rc={p.returncode}\n{out[-1200:]}")
        sys.exit(1)
    ppl = ppl_lines[-1].strip().split("Final estimate: ")[-1]
    spd = spd_lines[-1].strip().split("perplexity: ")[-1].split(" - ETA")[0] if spd_lines else "?"
    print(f"[{label:12s}] {spd:22s} | {ppl}")
    return ppl


def test_server(bin_dir, model, text_file, label, port):
    exe = os.path.join(bin_dir, "llama-server.exe" if os.name == "nt" else "llama-server")
    cmd = [
        exe, "-m", model, "--host", "127.0.0.1", "--port", str(port),
        "-c", "4096", "-ngl", "99", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
        "--spec-type", "ngram-mod",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"{label} server failed to start")

        def post_comp(prompt, n_predict=128):
            body = json.dumps({
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode())

        post_comp("Hello", 8)
        p1 = "Write a concise Python function implementing Dijkstra's shortest path algorithm using heapq, then state its time complexity:\n"
        r1 = post_comp(p1, 160)

        with open(text_file, "r", encoding="utf-8") as f:
            txt = f.read()
        p2 = txt + "\n\nRewrite the SpscRingBuffer class above verbatim, adding a `size_t capacity() const noexcept { return N - 1; }` method right after `try_pop`:\n```cpp\n"
        r2 = post_comp(p2, 200)

        t1, t2 = r1.get("timings", {}), r2.get("timings", {})
        print(
            f"[{label}] Fresh decode: {t1.get('predicted_per_second', 0):.2f} tok/s ({t1.get('predicted_n')} toks) | "
            f"ngram-mod edit: {t2.get('predicted_per_second', 0):.2f} tok/s ({t2.get('predicted_n')} toks, "
            f"draft_acc={t2.get('draft_n_accepted', 0)}/{t2.get('draft_n', 0)})"
        )
        return r1["content"], r2["content"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main():
    ap = argparse.ArgumentParser(description="Verify zero numerical drift between stock and custom builds.")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--stock-dir", required=True, help="Directory with stock llama-perplexity/llama-server")
    ap.add_argument("--custom-dir", required=True, help="Directory with custom Blackwell binaries")
    ap.add_argument("--text", default=os.path.join(os.path.dirname(__file__), "verify_text.txt"))
    ap.add_argument("--batches", default="1,2,3,4,6,8,256", help="Comma-separated batch sizes to verify")
    args = ap.parse_args()

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    all_ok = True
    print(f"=== 1. MULTI-BATCH PERPLEXITY PARITY ({batches}) ===")
    for b in batches:
        sp = run_ppl(args.stock_dir, args.model, args.text, f"STOCK  b={b}", b)
        cp = run_ppl(args.custom_dir, args.model, args.text, f"CUSTOM b={b}", b)
        eq = (sp == cp)
        print(f"  -> b={b} exact match: {eq}")
        all_ok = all_ok and eq

    print("\n=== 2. DETERMINISTIC GREEDY + NGRAM-MOD SERVER ===")
    so1, so2 = test_server(args.stock_dir, args.model, args.text, "STOCK ", 18082)
    co1, co2 = test_server(args.custom_dir, args.model, args.text, "CUSTOM", 18083)

    ok_srv = (so1 == co1) and (so2 == co2)
    print(f"\nFresh greedy exact: {so1 == co1} | ngram-mod edit exact: {so2 == co2}")
    sys.exit(0 if (all_ok and ok_srv) else 1)


if __name__ == "__main__":
    main()
