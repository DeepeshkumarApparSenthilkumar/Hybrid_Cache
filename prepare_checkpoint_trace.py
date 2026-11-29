from pathlib import Path
import shutil

base = Path("/workspace/.venvs/hybrid-cache/lib/python3.12/site-packages/vllm/v1/core")
out = Path("/workspace/Hybrid_Cache/results/runtime/falcon")
backup = out / "source_evidence"
backup.mkdir(parents=True, exist_ok=True)

manager = base / "single_type_kv_cache_manager.py"
pool = base / "block_pool.py"

for src in (manager, pool):
    dst = backup / (src.name + ".pre_trace")
    if not dst.exists():
        shutil.copy2(src, dst)
    print("BACKUP:", dst)

text = manager.read_text()
needle = """                    self._checkpoints[request_id] = (
                        checkpoint_position,
                        checkpoint_idx,
                    )"""
assert text.count(needle) == 1, "Checkpoint assignment location changed"

text = text.replace(
    needle,
    needle + """
                    print(
                        f"[HC_TRACE] CHECKPOINT_SELECTED "
                        f"request={request_id} "
                        f"position={checkpoint_position} "
                        f"block_idx={checkpoint_idx}",
                        flush=True,
                    )""",
)

needle2 = """            return self.block_pool.cache_partial_block(
                request=request,
                block=checkpoint_block,"""
assert text.count(needle2) == 1, "Checkpoint registration location changed"

text = text.replace(
    needle2,
    """            print(
                f"[HC_TRACE] CHECKPOINT_REGISTER_ATTEMPT "
                f"request={request.request_id} "
                f"position={checkpoint_position} "
                f"block_id={checkpoint_block.block_id}",
                flush=True,
            )
""" + needle2,
)

needle3 = """        partial_hash = self.block_pool.cache_partial_block(
            request=request,
            block=source_block,"""
assert text.count(needle3) == 1, "Partial-tail registration location changed"

text = text.replace(
    needle3,
    """        print(
            f"[HC_TRACE] PARTIAL_TAIL_REGISTER_ATTEMPT "
            f"request={request.request_id} "
            f"position={num_tokens} "
            f"block_id={source_block.block_id}",
            flush=True,
        )
""" + needle3,
)

patched = out / "single_type_kv_cache_manager.traced.py"
patched.write_text(text)

print("TRACE_PREPARED:", patched)
print("ORIGINAL_UNCHANGED:", manager.read_text() != text)
print("READY_FOR_REVIEW")
