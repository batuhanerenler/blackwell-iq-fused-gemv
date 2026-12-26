#!/usr/bin/env python3
"""Reproducible v3.0 DFlash-2 + p_min benchmark harness for llama-server."""
import argparse
import json
import os
import subprocess
import time
import urllib.request

PROMPTS = {
    "fresh_code": (
        "Write a clean, self-contained Python implementation of a thread-safe LRU cache "
        "with per-key TTL expiration, O(1) get/put using a doubly linked list, and unit tests."
    ),
    "fresh_tr": (
        "Bir GPU uzerinde bellek bant genisligi siniri ile hesaplama siniri (roofline modeli) "
        "arasindaki farki teknik orneklerle ve formullerle acikla. Turkce yaz."
    ),
    "code_edit": (
        "Here is a Python module. Refactor it to add async support, type hints, and structured logging "
        "while keeping all method names and behavior intact:\n\n```python\n"
        "import time\nimport threading\nfrom collections import OrderedDict\n\n"
        "class RateLimiter:\n"
        "    def __init__(self, max_calls, period_sec):\n"
        "        self.max_calls = max_calls\n"
        "        self.period_sec = period_sec\n"
        "        self._lock = threading.Lock()\n"
        "        self._buckets = OrderedDict()\n\n"
        "    def allow(self, key):\n"
        "        now = time.monotonic()\n"
        "        with self._lock:\n"
        "            bucket = self._buckets.get(key)\n"
        "            if bucket is None:\n"
        "                bucket = []\n"
        "                self._buckets[key] = bucket\n"
        "            cutoff = now - self.period_sec\n"
        "            bucket[:] = [t for t in bucket if t > cutoff]\n"
        "            if len(bucket) >= self.max_calls:\n"
        "                return False\n"
        "            bucket.append(now)\n"
        "            self._buckets.move_to_end(key)\n"
        "            if len(self._buckets) > 10000:\n"
        "                self._buckets.popitem(last=False)\n"
        "            return True\n\n"
        "    def remaining(self, key):\n"
        "        now = time.monotonic()\n"
        "        with self._lock:\n"
        "            bucket = self._buckets.get(key, [])\n"
        "            cutoff = now - self.period_sec\n"
        "            valid = [t for t in bucket if t > cutoff]\n"
        "            return max(0, self.max_calls - len(valid))\n"
        "```\n"
    ),
}


def wait_ready(port, proc, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def query(port, prompt, max_tokens=512):
    payload = json.dumps({
        "model": "Muse-Glimmer-1.5-30B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="Path to llama-server executable")
    ap.add_argument("--model", required=True, help="Path to main GGUF model")
    ap.add_argument("--draft", required=True, help="Path to DFlash-2 draft GGUF model")
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--n-max", type=int, default=15)
    ap.add_argument("--p-min", type=float, default=0.50)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    cmd = [
        args.server, "-m", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "-c", "131072", "-np", "2", "--kv-unified",
        "-ngl", "99", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
        "-md", args.draft, "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16",
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", str(args.n_max),
        "--spec-draft-p-min", f"{args.p_min:.2f}",
        "--fit", "on", "--fit-target", "512", "-t", "8", "--jinja",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_ready(args.port, proc):
            raise RuntimeError("llama-server failed to start")
        query(args.port, "Say OK.", max_tokens=8)
        for name, prompt in PROMPTS.items():
            t = query(args.port, prompt, max_tokens=args.max_tokens)
            dn = t.get("draft_n", 0) or 0
            da = t.get("draft_n_accepted", 0) or 0
            pct = (100.0 * da / dn) if dn else 0.0
            print(f"{name:<12} | {t.get('predicted_per_second', 0):6.2f} tok/s | "
                  f"n={t.get('predicted_n', 0):3d} | draft={da:3d}/{dn:4d} ({pct:4.1f}%)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
