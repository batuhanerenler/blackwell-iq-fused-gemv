#!/usr/bin/env python3
"""Reproducible v4.0 KV Cache benchmark: 16K PPL, 0/64K/112K scaling, and 47K 5-needle NIAH + DFlash-2."""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

NEEDLES = [
    ("N1_10%", "PROJECT_ORION_KEY = 'K7X-9421-DELTA' (port 58123)"),
    ("N2_30%", "THERMAL_LIMIT_BLACKWELL = 87.45 degrees Celsius (sensor_id=0x4B9)"),
    ("N3_50%", "SECRET_SHARD_CHECKSUM = 'A9F0-331C-E82B' owned by engineer Clara Vance"),
    ("N4_75%", "QUANT_OVERRIDE_SEED = 77319042 for layer_index 39"),
    ("N5_90%", "FINAL_RELEASE_CODENAME = 'HYPERION-KV4' scheduled for 2027-04-19"),
]
EXPECTED = [
    "K7X-9421-DELTA", "58123", "87.45", "0x4B9",
    "A9F0-331C-E82B", "Clara Vance", "77319042", "39",
    "HYPERION-KV4", "2027-04-19",
]
QUESTION = (
    "Above is a large code archive containing 5 embedded CRITICAL_RECORD entries (N1_10% through N5_90%). "
    "Extract ALL 5 exact values verbatim as a concise JSON object with keys: "
    "PROJECT_ORION_KEY, port, THERMAL_LIMIT_BLACKWELL, sensor_id, SECRET_SHARD_CHECKSUM, engineer, "
    "QUANT_OVERRIDE_SEED, layer_index, FINAL_RELEASE_CODENAME, scheduled_date."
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
    ap.add_argument("--draft", default="", help="Optional path to DFlash-2 draft GGUF for NIAH test")
    ap.add_argument("--corpus", required=True, help="Path to text/code file (>= 160 KB) for PPL & NIAH haystack")
    ap.add_argument("--swa-f16", action="store_true", help="Enable LLAMA_KV_SWA_F16=1 hybrid SWA-F16 KV")
    ap.add_argument("--port", type=int, default=18095)
    args = ap.parse_args()

    env = os.environ.copy()
    env["LLAMA_KV_SWA_F16"] = "1" if args.swa_f16 else "0"
    ext = ".exe" if os.name == "nt" else ""
    ppl_exe = os.path.join(args.bin_dir, "llama-perplexity" + ext)
    bench_exe = os.path.join(args.bin_dir, "llama-bench" + ext)
    srv_exe = os.path.join(args.bin_dir, "llama-server" + ext)

    pairs = [("f8_e4m3", "f8_e4m3"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")]

    print(f"=== 16K Long-Context Perplexity (LLAMA_KV_SWA_F16={env['LLAMA_KV_SWA_F16']}) ===")
    for ctk, ctv in pairs:
        p = subprocess.run(
            [ppl_exe, "-m", args.model, "-f", args.corpus, "-ngl", "99", "-fa", "on",
             "-c", "16384", "--chunks", "1", "-b", "2048", "-ub", "512", "-ctk", ctk, "-ctv", ctv, "-t", "8"],
            capture_output=True, text=True, env=env,
        )
        m = re.search(r"Final estimate: PPL = ([0-9.]+)", p.stdout + p.stderr)
        print(f"  K={ctk:<7} V={ctv:<7} | 16K PPL = {m.group(1) if m else 'ERR'}")

    print(f"\n=== 0 / 64K / 112K Decode Scaling (LLAMA_KV_SWA_F16={env['LLAMA_KV_SWA_F16']}) ===")
    for ctk, ctv in pairs:
        p = subprocess.run(
            [bench_exe, "-m", args.model, "-ngl", "99", "-fa", "1", "-p", "0", "-n", "64",
             "-d", "0,65536,114688", "-ctk", ctk, "-ctv", ctv, "-r", "2"],
            capture_output=True, text=True, env=env,
        )
        vals = [ln.split("|")[-2].strip() for ln in p.stdout.splitlines() if "tg64" in ln]
        print(f"  K={ctk:<7} V={ctv:<7} | d=0,64K,112K -> {vals}")

    if args.draft and os.path.exists(args.draft):
        print(f"\n=== 47K 5-Needle NIAH + DFlash-2 (LLAMA_KV_SWA_F16={env['LLAMA_KV_SWA_F16']}) ===")
        with open(args.corpus, encoding="utf-8", errors="replace") as f:
            base_chunk = f.read()[:36000]
        full_hay = "\n".join(f"\n### ARCHIVE_SEGMENT_{i:02d} ###\n" + base_chunk for i in range(4))
        L = len(full_hay)
        hay = full_hay
        for (tag, text), pos in zip(reversed(NEEDLES), reversed([int(L * p) for p in (0.10, 0.30, 0.50, 0.75, 0.90)])):
            hay = hay[:pos] + f"\n/* CRITICAL_RECORD {tag}: {text} */\n" + hay[pos:]

        for ctk, ctv in pairs:
            cmd = [
                srv_exe, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
                "-c", "65536", "-np", "1", "-ngl", "99", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
                "-md", args.draft, "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16",
                "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "--spec-draft-p-min", "0.50",
                "--fit", "on", "--fit-target", "1024", "-t", "8", "--jinja",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            try:
                if not wait_ready(args.port, proc):
                    print(f"  K={ctk:<7} V={ctv:<7} | FAILED TO START")
                    continue
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "Muse-Glimmer-1.5-30B",
                        "messages": [{"role": "user", "content": hay + "\n\n" + QUESTION}],
                        "temperature": 0.0, "seed": 42, "max_tokens": 512,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                body = json.loads(urllib.request.urlopen(req, timeout=300).read())
                t = body["timings"]
                msg = body["choices"][0]["message"]
                txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
                hits = sum(1 for tok in EXPECTED if tok in txt)
                da, dn = t.get("draft_n_accepted", 0) or 0, t.get("draft_n", 0) or 0
                print(f"  K={ctk:<7} V={ctv:<7} | prompt={t.get('prompt_n')}t | "
                      f"gen={t.get('predicted_per_second', 0):6.2f} tok/s (acc {da}/{dn}) | recall={hits}/10")
            finally:
                proc.terminate()
                proc.wait(timeout=10)
                time.sleep(1.0)


if __name__ == "__main__":
    main()
