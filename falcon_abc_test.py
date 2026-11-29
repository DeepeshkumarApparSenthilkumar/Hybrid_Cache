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
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)

def metrics():
    text = urllib.request.urlopen(BASE + "/metrics").read().decode()
    wanted = (
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
        "prompt_tokens_cached_total",
        "kv_cache_usage_perc",
    )
    result = {}
    for line in text.splitlines():
        if line.startswith("vllm:") and "_created" not in line:
            name = line.split("{")[0].replace("vllm:", "")
            if name in wanted:
                result[name] = float(line.rsplit(" ", 1)[-1])
    return result

def token_count(prompt):
    response = post("/tokenize", {
        "model": "falcon-h1",
        "prompt": prompt,
    })
    return len(response["tokens"])

def make_prefix(target):
    words = ["research", "cache", "attention", "state",
             "memory", "inference", "serving", "token"]
    text = ""
    i = 0
    while token_count(text) < target:
        text += words[i % len(words)] + " "
        i += 1
    return text

print("Building shared prefix...", flush=True)
prefix = make_prefix(1665)

prompts = {
    "A": prefix + " Explain the result for experiment A.",
    "B": prefix + " Explain the result for experiment B.",
    "C": prefix + " Explain the result for experiment C.",
}

records = []
previous = metrics()

for name, prompt in prompts.items():
    n_tokens = token_count(prompt)
    print(f"\nREQUEST {name}: {n_tokens} prompt tokens", flush=True)

    start = time.perf_counter()
    response = post("/v1/completions", {
        "model": "falcon-h1",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
    })
    elapsed = time.perf_counter() - start

    current = metrics()
    delta = {
        key: current.get(key, 0) - previous.get(key, 0)
        for key in (
            "prefix_cache_queries_total",
            "prefix_cache_hits_total",
            "prompt_tokens_cached_total",
        )
    }

    record = {
        "request": name,
        "prompt_tokens": n_tokens,
        "elapsed_seconds": elapsed,
        "metrics_delta": delta,
        "usage": response.get("usage", {}),
    }
    records.append(record)

    print(json.dumps(record, indent=2), flush=True)
    previous = current

output = OUT / "falcon_abc_results.json"
output.write_text(json.dumps(records, indent=2))
print(f"\nRESULTS SAVED: {output}")
