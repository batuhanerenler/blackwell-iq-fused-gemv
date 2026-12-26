#!/usr/bin/env python3
"""Verify zero numerical drift between stock and custom Blackwell ggml-cuda binaries.

Checks:
1. Perplexity with -b 1 -ub 1 (exercises 100% of decode MMVQ/mixed/unary_q8_1 kernels)
2. Perplexity with -b 256 -ub 256 (exercises prefill MMQ/FA path)
3. Live llama-server deterministic greedy generation (temp=0, seed=42) + ngram-mod edit
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def run_ppl(bin_dir, model, text_file, label, batch_args):
    exe = os.path.join(bin_dir, "llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    cmd = [
        exe, "-m", model, "-f", text_file,
        "-ngl", "99", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
        "-c", "256", "--chunks", "2",
    ] + batch_args
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    ppl_lines = [l for l in out.splitlines() if "Final estimate: PPL =" in l]
    if p.returncode != 0 or not ppl_lines:
        print(f"[{label}] FAILED rc={p.returncode}\n{out[-1200:]}")
        sys.exit(1)
    line = ppl_lines[-1].strip()
    print(f"[{label}] {line}")
    return line.split("Final estimate: ")[-1]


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
            with urllib.request.urlopen(req, timeout=120) as r:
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
    args = ap.parse_args()

    print("=== 1. PERPLEXITY CHECK (b=1, ub=1 -> decode kernels) ===")
    s1 = run_ppl(args.stock_dir, args.model, args.text, "STOCK  b=1", ["-b", "1", "-ub", "1"])
    c1 = run_ppl(args.custom_dir, args.model, args.text, "CUSTOM b=1", ["-b", "1", "-ub", "1"])

    print("\n=== 2. PERPLEXITY CHECK (b=256 -> prefill kernels) ===")
    s2 = run_ppl(args.stock_dir, args.model, args.text, "STOCK  b=256", ["-b", "256", "-ub", "256"])
    c2 = run_ppl(args.custom_dir, args.model, args.text, "CUSTOM b=256", ["-b", "256", "-ub", "256"])

    print("\n=== 3. DETERMINISTIC GREEDY + NGRAM-MOD SERVER ===")
    so1, so2 = test_server(args.stock_dir, args.model, args.text, "STOCK ", 18082)
    co1, co2 = test_server(args.custom_dir, args.model, args.text, "CUSTOM", 18083)

    ok = (s1 == c1) and (s2 == c2) and (so1 == co1) and (so2 == co2)
    print(f"\nPPL b=1 exact: {s1 == c1} | PPL b=256 exact: {s2 == c2}")
    print(f"Fresh greedy exact: {so1 == co1} | ngram-mod edit exact: {so2 == co2}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
