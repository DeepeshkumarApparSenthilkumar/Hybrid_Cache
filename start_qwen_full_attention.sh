#!/usr/bin/env bash
set -euo pipefail

OUT=/workspace/Hybrid_Cache/results/runtime
FALCON="$OUT/falcon"
QWEN="$OUT/qwen_full_attention"
SRC=/workspace/.venvs/hybrid-cache/lib/python3.12/site-packages/vllm/v1/core/single_type_kv_cache_manager.py
PY=/workspace/.venvs/hybrid-cache/bin/python
VLLM=/workspace/.venvs/hybrid-cache/bin/vllm

mkdir -p "$QWEN"

echo "===== PRESERVE FALCON EVIDENCE ====="
test -s "$FALCON/falcon_fullblock_trace.txt"
test -s "$FALCON/source_evidence/single_type_kv_cache_manager.py.pre_trace"

echo "===== STOP FALCON ====="
if [ -f "$FALCON/server_traced.pid" ]; then
    kill "$(cat "$FALCON/server_traced.pid")" 2>/dev/null || true
fi

pkill -TERM -f '[v]llm serve tiiuae/Falcon-H1-0.5B-Base' || true

for i in $(seq 1 40); do
    if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "ERROR: Port 8000 is still serving. Not starting Qwen."
    exit 1
fi

echo "===== RESTORE ORIGINAL VLLM SOURCE ====="
cp "$FALCON/source_evidence/single_type_kv_cache_manager.py.pre_trace" "$SRC"
"$PY" -m py_compile "$SRC"

if grep -q '\[HC_TRACE\]' "$SRC"; then
    echo "ERROR: Instrumentation remains in source."
    exit 1
fi

echo "ORIGINAL_VLLM_RESTORED=YES"

echo "===== START QWEN FULL ATTENTION ====="
nohup "$VLLM" serve Qwen/Qwen2.5-0.5B-Instruct \
    --served-model-name qwen-full \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.55 \
    --enable-prefix-caching \
    > "$QWEN/server.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$QWEN/server.pid"
echo "SERVER_PID=$PID"

echo "===== WAIT FOR HEALTH ====="
for i in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "QWEN_SERVER_HEALTHY=YES"
        echo "===== CACHE CONFIGURATION ====="
        grep -E 'block_size|block size|GPU KV cache size|GPU KV cache' \
            "$QWEN/server.log" | tail -12 || true
        exit 0
    fi

    if ! kill -0 "$PID" 2>/dev/null; then
        echo "QWEN_SERVER_EXITED"
        tail -50 "$QWEN/server.log"
        exit 1
    fi

    sleep 2
done

echo "QWEN_STARTUP_TIMEOUT"
tail -50 "$QWEN/server.log"
exit 1
