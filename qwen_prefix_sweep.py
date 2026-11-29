import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
OUT = Path("/workspace/Hybrid_Cache/results/runtime/qwen_full_attention")
OUT.mkdir(parents=True, exist_ok=True)

def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)

def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=20) as r:
        text = r.read().decode()
    result = {}
    for name in (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prompt_tokens_cached_total",
    ):
        result[name.split(":")[1]] = sum(
            float(line.split()[-1])
            for line in text.splitlines()
            if line.startswith(name + "{") or line.startswith(name + " ")
        )
    return result

def tokens(s):
    return len(post("/tokenize", {"model": "qwen-full", "prompt": s})["tokens"])

def complete(prompt):
    before = metrics()
    t0 = time.perf_counter()
    response = post("/v1/completions", {
        "model": "qwen-full",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
    })
    elapsed = time.perf_counter() - t0
    after = metrics()
    return {
        "prompt_tokens": response["usage"]["prompt_tokens"],
        "elapsed_seconds": elapsed,
        "metrics_delta": {
            k: after[k] - before[k] for k in before
        },
    }

results = []

for target in (256, 512, 832, 1024, 1664, 2048):
    prefix = f"Unique experiment {target}. " + (
        "Artificial intelligence inference cache analysis. " * 100
    )
    while tokens(prefix) < target:
        prefix += "Additional experimental context about attention memory. "

    # Trim by words to approach the target without exceeding it greatly.
    words = prefix.split()
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokens(" ".join(words[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    prefix = " ".join(words[:lo])

    a = prefix + " Explain experiment A."
    b = prefix + " Explain experiment B."

    ra = complete(a)
    rb = complete(b)

    row = {
        "target_shared_tokens": target,
        "actual_shared_prefix_tokens": tokens(prefix),
        "A": ra,
        "B": rb,
    }
    results.append(row)

    print(
        f"target={target} "
        f"shared={row['actual_shared_prefix_tokens']} "
        f"A_hits={ra['metrics_delta']['prefix_cache_hits_total']:.0f} "
        f"B_hits={rb['metrics_delta']['prefix_cache_hits_total']:.0f} "
        f"B_time={rb['elapsed_seconds']:.4f}s",
        flush=True,
    )

path = OUT / "qwen_prefix_sweep.json"
path.write_text(json.dumps(results, indent=2))
print("RESULTS_SAVED:", path)
