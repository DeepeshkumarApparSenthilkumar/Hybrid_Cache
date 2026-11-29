import json
import time
import threading
import subprocess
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
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)

def metric_snapshot():
    with urllib.request.urlopen(BASE + "/metrics", timeout=5) as r:
        lines = r.read().decode().splitlines()

    names = (
        "kv_cache_usage_perc",
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
        "prompt_tokens_total",
        "prompt_tokens_cached_total",
        "num_preemptions_total",
    )

    result = {}
    for name in names:
        values = []
        for line in lines:
            if line.startswith("vllm:" + name + "{") or line.startswith(
                "vllm:" + name + " "
            ):
                values.append(float(line.split()[-1]))
        result[name] = sum(values) if values else None
    return result

def gpu_used_mib():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i", "0",
        ],
        text=True,
        timeout=10,
    )
    return int(result.strip().splitlines()[0])

def tokenize(text):
    return post("/tokenize", {
        "model": "falcon-h1",
        "prompt": text,
    })["tokens"]

results = []

for target in (512, 1024, 2048, 4096, 6144):
    seed = tokenize(
        f"Unique Falcon memory scaling case {target}. "
        + "Study the relationship between inference context, "
          "attention KV memory, and recurrent state. " * 1500
    )

    prompt_ids = seed[:target]

    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                snapshot = metric_snapshot()
                samples.append({
                    "time": time.time(),
                    "kv_cache_usage_perc": snapshot["kv_cache_usage_perc"],
                    "gpu_used_mib": gpu_used_mib(),
                })
            except Exception as exc:
                samples.append({"time": time.time(), "error": str(exc)})
            stop.wait(0.05)

    before = metric_snapshot()
    baseline_gpu = gpu_used_mib()

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()

    started = time.perf_counter()
    error = None
    response = None

    try:
        response = post("/v1/completions", {
            "model": "falcon-h1",
            "prompt": prompt_ids,
            "max_tokens": 128,
            "temperature": 0,
        })
    except Exception as exc:
        error = str(exc)
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        thread.join(timeout=10)

    after = metric_snapshot()

    valid = [
        sample for sample in samples
        if sample.get("kv_cache_usage_perc") is not None
    ]

    row = {
        "target_tokens": target,
        "actual_prompt_tokens": len(prompt_ids),
        "elapsed_seconds": elapsed,
        "completion_tokens": (
            response["usage"]["completion_tokens"]
            if response else None
        ),
        "baseline_gpu_mib": baseline_gpu,
        "peak_sampled_gpu_mib": max(
            (s["gpu_used_mib"] for s in valid),
            default=None,
        ),
        "peak_sampled_kv_usage_perc": max(
            (s["kv_cache_usage_perc"] for s in valid),
            default=None,
        ),
        "samples": samples,
        "metric_deltas": {
            k: (
                after[k] - before[k]
                if before[k] is not None and after[k] is not None
                else None
            )
            for k in before
            if k != "kv_cache_usage_perc"
        },
        "error": error,
    }

    results.append(row)

    print(
        f"context={target} "
        f"elapsed={elapsed:.3f}s "
        f"peak_kv_usage={row['peak_sampled_kv_usage_perc']} "
        f"gpu_baseline={baseline_gpu}MiB "
        f"gpu_peak={row['peak_sampled_gpu_mib']}MiB "
        f"samples={len(valid)} "
        f"error={error}",
        flush=True,
    )

path = OUT / "falcon_memory_scaling.json"
path.write_text(json.dumps(results, indent=2))
print("RESULTS_SAVED:", path)
