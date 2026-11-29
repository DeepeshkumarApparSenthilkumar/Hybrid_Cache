#!/usr/bin/env bash
set -euo pipefail

PY=/workspace/.venvs/hybrid-cache/bin/python
VLLM=/workspace/.venvs/hybrid-cache/bin/vllm
OUT=/workspace/Hybrid_Cache/results/runtime/falcon
SRC=/workspace/.venvs/hybrid-cache/lib/python3.12/site-packages/vllm/v1/core/single_type_kv_cache_manager.py

echo "===== VERIFY BACKUP ====="
test -s "$OUT/source_evidence/single_type_kv_cache_manager.py.pre_trace"
test -s "$OUT/single_type_kv_cache_manager.traced.py"

echo "===== STOP EXISTING SERVER ====="
if [ -f "$OUT/server.pid" ]; then
    kill "$(cat "$OUT/server.pid")" 2>/dev/null || true
fi

pkill -TERM -f '[v]llm serve tiiuae/Falcon-H1-0.5B-Base' || true

for i in $(seq 1 30); do
    if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "ERROR: Existing server still responds. Trace not installed."
    exit 1
fi

echo "===== INSTALL TRACE ====="
cp "$OUT/single_type_kv_cache_manager.traced.py" "$SRC"
"$PY" -m py_compile "$SRC"

echo "===== START TRACED FALCON ====="
nohup "$VLLM" serve tiiuae/Falcon-H1-0.5B-Base \
    --served-model-name falcon-h1 \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.55 \
    --enable-prefix-caching \
    > "$OUT/server_traced.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$OUT/server_traced.pid"
echo "SERVER_PID=$PID"

echo "===== WAIT FOR HEALTH ====="
for i in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "TRACED_SERVER_HEALTHY=YES"
        echo "TRACE_LOG=$OUT/server_traced.log"
        exit 0
    fi

    if ! kill -0 "$PID" 2>/dev/null; then
        echo "SERVER_EXITED"
        tail -60 "$OUT/server_traced.log"
        exit 1
    fi

    sleep 2
done

echo "SERVER_STARTUP_TIMEOUT"
tail -60 "$OUT/server_traced.log"
exit 1
