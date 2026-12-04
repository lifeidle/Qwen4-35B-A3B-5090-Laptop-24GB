"""Benchmark the local Qwen4-35B-A3B UD-IQ4_XS llama.cpp server.

The server must already be running (see scripts/start-qwen4-24g.bat).
Results are written to benchmarks/results.json next to this file.
"""

import concurrent.futures
import json
import subprocess
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8082"
OUT = Path(__file__).with_name("results.json")


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready():
    for _ in range(60):
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("server not ready on " + URL)


def vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    used, total = [int(x.strip()) for x in out.split(",")]
    return {"used_mib": used, "total_mib": total, "used_pct": round(100 * used / total, 1)}


def summarize(resp, wall_s):
    t = resp.get("timings") or {}
    u = resp.get("usage") or {}
    return {
        "wall_s": round(wall_s, 2),
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "prompt_tps": round(t.get("prompt_per_second", 0), 1),
        "decode_tps": round(t.get("predicted_per_second", 0), 1),
        "draft_n": t.get("draft_n"),
        "draft_accepted": t.get("draft_n_accepted"),
        "answer": (resp["choices"][0]["message"].get("content") or "")[:180],
    }


def chat(prompt, effort="low", max_tokens=256):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    r = post("/v1/chat/completions", payload)
    return summarize(r, time.time() - t0)


def approx_tokens(text):
    r = post("/tokenize", {"content": text, "add_special": False})
    return len(r.get("tokens", []))


def long_prompt(target_tokens, seed):
    base = (
        "The cache holds quantized mixture-of-experts weights and a small attention state. "
        "Each token is routed to eight experts out of 256, and the n-gram table is read from memory. "
        "Prompt processing is bandwidth bound while decoding is latency bound. "
    )
    parts = [f"Context marker {seed}. "]
    while approx_tokens(" ".join(parts)) < target_tokens:
        parts.append(base)
    parts.append("\nQuestion: What is the main bottleneck during prompt processing and during decoding? Answer briefly.")
    return " ".join(parts)


def main():
    wait_ready()
    results = {"server": URL, "model": "Qwen4-35B-A3B UD-IQ4_XS", "scenarios": {}}
    s = results["scenarios"]

    # 1) cold and warm short chat (the first request after load pays the engram warm-up)
    cold = chat("用两句话介绍你自己，并回答：1+1 等于几？", "low", 256)
    s["short_cold"] = cold
    s["short_warm"] = chat("用中文写一句关于夏天的短句。", "low", 128)
    results["vram_after_short"] = vram()

    # 2) prompt length scaling
    for target in (2048, 8192, 16384, 30000):
        key = f"prompt_{target // 1024}k"
        r = chat(long_prompt(target, f"L{target}-{int(time.time())}"), "off", 128)
        s[key] = r
        results[f"vram_after_{key}"] = vram()

    # 3) reasoning effort on the same coding task
    code_q = "写一个 Python 函数 judge_prime(n) 判断质数，并给出时间复杂度。直接给代码。"
    for effort in ("off", "low", "high"):
        s[f"reasoning_{effort}"] = chat(code_q, effort, 1024 if effort == "high" else 512)

    # 4) concurrency: aggregate throughput with 1 / 2 / 4 simultaneous real generation requests
    topics = ["夏天的雨", "秋日的森林", "冬夜的灯", "清晨的街道"]
    for n in (1, 2, 4):
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            rs = list(ex.map(lambda i: chat(f"请用中文写一篇约150字的短文，主题是{topics[i]}，不要停。", "off", 192), range(n)))
        wall = time.time() - t0
        total_out = sum(r["completion_tokens"] or 0 for r in rs)
        s[f"concurrency_{n}"] = {
            "wall_s": round(wall, 2),
            "requests": n,
            "total_completion_tokens": total_out,
            "aggregate_decode_tps": round(total_out / wall, 1),
            "per_request_decode_tps": [r["decode_tps"] for r in rs],
        }
        results[f"vram_after_concurrency_{n}"] = vram()

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
