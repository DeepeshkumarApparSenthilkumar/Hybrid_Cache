import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
OUT = Path("/workspace/Hybrid_Cache/results/runtime/falcon")
OUT.mkdir(parents=True, exist_ok=True)

def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)

def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=20) as response:
        lines = response.read().decode().splitlines()

    result = {}
    for name in (
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
        "prompt_tokens_cached_total",
    ):
        result[name] = sum(
            float(line.split()[-1])
            for line in lines
            if line.startswith("vllm:" + name + "{")
            or line.startswith("vllm:" + name + " ")
        )
    return result

def tokenize(text):
    return post("/tokenize", {
        "model": "falcon-h1",
        "prompt": text,
    })["tokens"]

def complete(token_ids):
    before = metrics()
    start = time.perf_counter()

    response = post("/v1/completions", {
        "model": "falcon-h1",
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0,
    })

    elapsed = time.perf_counter() - start
    after = metrics()

    return {
        "prompt_tokens": response["usage"]["prompt_tokens"],
        "elapsed_seconds": elapsed,
        "metrics_delta": {
            k: after[k] - before[k]
            for k in before
        },
    }

results = []

for target in (256, 512, 832, 1024, 1664, 2048):
    seed = tokenize(
        f"Falcon controlled cache experiment {target}. "
        + "Hybrid attention recurrent state caching analysis. " * 500
    )

    prefix = seed[:target]

    # Different suffixes, identical token-ID prefix.
    suffix_a = tokenize(" Experiment A conclusion.")
    suffix_b = tokenize(" Experiment B conclusion.")

    prompt_a = prefix + suffix_a
    prompt_b = prefix + suffix_b

    a = complete(prompt_a)
    b = complete(prompt_b)

    row = {
        "target_shared_tokens": target,
        "actual_shared_prefix_tokens": len(prefix),
        "A": a,
        "B": b,
    }
    results.append(row)

    print(
        f"target={target} "
        f"shared={len(prefix)} "
        f"A_hits={a['metrics_delta']['prefix_cache_hits_total']:.0f} "
        f"B_hits={b['metrics_delta']['prefix_cache_hits_total']:.0f} "
        f"B_time={b['elapsed_seconds']:.4f}s",
        flush=True,
    )

path = OUT / "falcon_prefix_sweep.json"
path.write_text(json.dumps(results, indent=2))
print("RESULTS_SAVED:", path)
