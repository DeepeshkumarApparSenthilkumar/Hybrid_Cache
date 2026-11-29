#!/usr/bin/env bash
set -euo pipefail

BASE=/workspace/Hybrid_Cache/results/runtime
QWEN="$BASE/qwen_full_attention"
FALCON="$BASE/falcon"
VLLM=/workspace/.venvs/hybrid-cache/bin/vllm
SRC=/workspace/.venvs/hybrid-cache/lib/python3.12/site-packages/vllm/v1/core/single_type_kv_cache_manager.py

echo "===== VERIFY SAVED QWEN RESULTS ====="
test -s "$QWEN/qwen_prefix_sweep.json" || exit 1

echo "===== VERIFY ORIGINAL VLLM SOURCE ====="
if grep -q '\[HC_TRACE\]' "$SRC"; then
    echo "ERROR: Tracing instrumentation is still installed"
    exit 1
fi

echo "===== STOP QWEN ====="
if [ -f "$QWEN/server.pid" ]; then
    kill "$(cat "$QWEN/server.pid")" 2>/dev/null || true
fi

for i in $(seq 1 45); do
    if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "ERROR: Previous server is still responding"
    exit 1
fi

echo "===== START FALCON COMPARISON SERVER ====="
nohup "$VLLM" serve tiiuae/Falcon-H1-0.5B-Base \
    --served-model-name falcon-h1 \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.55 \
    --enable-prefix-caching \
    > "$FALCON/server_comparison.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$FALCON/server_comparison.pid"

echo "===== WAIT FOR HEALTH ====="
for i in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "FALCON_COMPARISON_HEALTHY=YES"
        grep -aE 'kv lcm block sizes|Mamba cache mode' \
            "$FALCON/server_comparison.log" | tail -5 || true
        exit 0
    fi

    if ! kill -0 "$PID" 2>/dev/null; then
        echo "FALCON_SERVER_EXITED"
        tail -50 "$FALCON/server_comparison.log"
        exit 1
    fi

    sleep 2
done

echo "FALCON_STARTUP_TIMEOUT"
tail -50 "$FALCON/server_comparison.log"
exit 1
