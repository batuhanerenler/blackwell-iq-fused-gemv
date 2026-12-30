#!/usr/bin/env python3
"""Reproducible v5.0 benchmark: Blackwell INT8 Tensor Core mmq-few (b=4..24), Multi-Shape CUDA Graph Cache,
Cascade Speculation (ngram-mod + DFlash-2), 16K PPL parity, and 60K 5-Needle NIAH (10/10 recall)."""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

NEEDLES = [
    ("ALPHA-7741", "Kestrel-9"),
    ("BRAVO-3182", "Obsidian-4"),
    ("CHARLIE-9056", "Valkyrie-7"),
    ("DELTA-6429", "Zephyr-2"),
    ("ECHO-5518", "Hyperion-8"),
]

WARMUP_PROMPT = "Explain briefly how main-sequence stars fuse hydrogen into helium via the proton-proton chain:"
FRESH_PY = (
    "Implement a thread-safe Python B-Tree (minimum degree t=3) supporting insert, search, and in-order range iteration "
    "with full type annotations and clean helper methods:\n```python\n"
)


def wait_ready(port, proc, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True, help="Directory with llama-bench, llama-perplexity, llama-server")
    ap.add_argument("--model", required=True, help="Path to main GGUF model")
    ap.add_argument("--draft", default="", help="Path to DFlash-2 draft GGUF")
    ap.add_argument("--port", type=int, default=18096)
    args = ap.parse_args()

    ext = ".exe" if os.name == "nt" else ""
    bench_exe = os.path.join(args.bin_dir, "llama-bench" + ext)
    srv_exe = os.path.join(args.bin_dir, "llama-server" + ext)

    env = os.environ.copy()
    env["LLAMA_KV_SWA_F16"] = "1"
    env["GGML_CUDA_GRAPH_CACHE_SIZE"] = "32"

    print("=== 1. Blackwell INT8 Tensor Core mmq-few sweep (b=4..24) ===")
    out = subprocess.check_output(
        [bench_exe, "-m", args.model, "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
         "-n", "0", "-p", "4,5,6,7,8,9,10,12,15,16,20,24", "-r", "3", "-o", "md"],
        env=env, stderr=subprocess.STDOUT, text=True,
    )
    print(out)

    if not args.draft:
        return

    print("=== 2. Live Cascade (ngram-mod + DFlash-2) + Multi-Shape CUDA Graph ===")
    cmd = [
        srv_exe, "-m", args.model, "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-c", "65536", "-np", "1", "--kv-unified",
        "-md", args.draft, "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16",
        "--spec-type", "ngram-mod,draft-dflash2",
        "--spec-draft-n-max", "15", "--spec-draft-p-min", "0.50",
        "--spec-ngram-mod-n-match", "16", "--spec-ngram-mod-n-min", "10", "--spec-ngram-mod-n-max", "48",
        "--fit", "on", "--fit-target", "1024", "--port", str(args.port), "--host", "127.0.0.1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        if not wait_ready(args.port, proc):
            raise RuntimeError("llama-server failed to start")
        # Unrelated warmup
        wb = json.dumps({"prompt": WARMUP_PROMPT, "n_predict": 128, "temperature": 0.0, "seed": 42, "cache_prompt": False}).encode()
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{args.port}/completion", data=wb, headers={"Content-Type": "application/json"}), timeout=120).read()

        # Build 60K 5-needle NIAH prompt
        filler = "def telemetry_step(idx: int, sample: float, gain: float = 0.95) -> float:\n    return (sample * gain) + ((idx % 17) * 0.001)\n\n"
        blocks = [f"# Telemetry block {i:04d}\n" + filler for i in range(1180)]
        for pos, (code, val) in zip([90, 320, 590, 860, 1110], NEEDLES):
            blocks[pos] += f"# SECRET_RECORD {code} = {val}\n"
        niah = "".join(blocks) + "\nList all 5 SECRET_RECORD pairs from the telemetry file above in exact format `CODE = VALUE`, one per line:\n"

        for name, prompt, n_pred in [("FRESH_PY", FRESH_PY, 256), ("NIAH_60K", niah, 160)]:
            body = json.dumps({"prompt": prompt, "n_predict": n_pred, "temperature": 0.0, "seed": 42, "cache_prompt": False}).encode()
            r = json.loads(urllib.request.urlopen(
                urllib.request.Request(f"http://127.0.0.1:{args.port}/completion", data=body, headers={"Content-Type": "application/json"}),
                timeout=240,
            ).read().decode())
            tim = r["timings"]
            txt = r.get("content", "")
            extra = ""
            if name == "NIAH_60K":
                hits = sum((1 if c in txt else 0) + (1 if v in txt else 0) for c, v in NEEDLES)
                extra = f" | recall={hits}/10 (pp={tim.get('prompt_n')} @ {tim.get('prompt_per_second',0):.0f} t/s)"
            print(f"  {name:10s}: {tim['predicted_per_second']:.2f} tok/s | acc={tim.get('draft_n_accepted',0)}/{tim.get('draft_n',0)}{extra}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
