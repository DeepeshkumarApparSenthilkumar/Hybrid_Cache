# Hybrid KV/State Cache Characterization in LLM Inference Serving

## 1. Experimental Scope

Engine: vLLM 0.34.0.

Models:
- Full attention: Qwen/Qwen2.5-0.5B-Instruct
- Hybrid: tiiuae/Falcon-H1-0.5B-Base

Experiments were conducted on an NVIDIA L40 GPU.

The study examines cache architecture, startup alignment, prefix reuse, checkpoint retention, memory scaling, and recurrent-state pre-copy behavior.

## 2. Cache Architecture (Requirement B)

The installed vLLM implementation contains KVCacheManager, UnitaryKVCacheCoordinator, HybridKVCacheCoordinator, SingleTypeKVCacheManager, MambaManager, and BlockPool.

The full-attention configuration uses a unitary coordinator. The hybrid configuration coordinates multiple cache groups, including recurrent-state management.

## 3. Startup Alignment (Requirement C)

Falcon startup logs consistently report resolved cache-group block sizes (832, 832).

The scheduler block size is their least common multiple:

`LCM(832, 832) = 832 tokens`.

This establishes the observed scheduler alignment. It does not independently establish physical copy counts or hash-block granularity.

## 4. Prefix Reuse (Requirement D)

| Target shared tokens | Qwen cached | Falcon cached |
|---:|---:|---:|
| 256 | 256 | 0 |
| 512 | 512 | 0 |
| 832 | 832 | 832 |
| 1024 | 1024 | 832 |
| 1664 | 1664 | 1664 |
| 2048 | 2048 | 1664 |

Falcon exhibited stepwise reuse at 832-token boundaries. Qwen supported finer-grained reuse in the tested cases.

Qwen's recorded shared-prefix length differed from its cache-hit count by one token at targets 832 and 1664. The discrepancy is preserved in the evidence.

Different prompt-construction methods prevent interpreting cross-model elapsed times as controlled performance comparisons.

## 5. Checkpoint Retention (Requirement E)

| Request | Prompt tokens | Cached tokens | Uncached tokens |
|---|---:|---:|---:|
| A | 1673 | 0 | 1673 |
| B | 1673 | 1664 | 9 |
| C | 1673 | 1664 | 9 |

The runtime trace selected the 1664-token checkpoint. The 832-token boundary was not retained in the traced request.

Four source-level retention-mask tests passed. Hypothetical mask configurations must not be confused with observed runtime checkpoint registrations.

## 6. Memory Scaling (Requirement F)

| Context tokens | Qwen occupancy (%) | Falcon occupancy (%) |
|---:|---:|---:|
| 512 | 0.0328 | 0.1291 |
| 1024 | 0.0590 | 0.1937 |
| 2048 | 0.1114 | 0.2582 |
| 4096 | 0.2162 | 0.4519 |
| 6144 | 0.3210 | 0.5810 |

Both models showed increasing sampled cache occupancy.

Occupancy percentages are relative to model-specific allocated cache capacities and must not be interpreted as absolute cache-memory comparisons.

## 7. GPU Recurrent-State Copying (Requirement H)

Boundary: 832 tokens.

Below-boundary control: 728 total tokens, 0 trace lines.

Boundary-crossing request: 928 total tokens, 256 trace lines per run.

The instrumentation supports boundary-triggered execution of the pre-copy kernel path. It does not quantify unique physical copies, transferred bytes, or postprocessing copies.

## 8. Limitations

- Different model architectures and prompt construction.
- Cache occupancy uses model-specific denominators.
- GPU memory is substantially preallocated.
- Kernel trace lines are not unique copy counts.
- Sparse checkpoint tests include hypothetical scenarios.
- Results describe the tested vLLM version and configuration.

## 9. Reproducibility

Evidence manifest: `results/runtime/research_evidence_manifest.json`.

Verified evidence files: 18.

Each manifest entry contains the evidence path, file size, and SHA-256 checksum.

## 10. Runtime Cache Allocation and State Management

### 10.1 Allocation workflow

In vLLM 0.34.0, KVCacheManager.allocate_slots() manages
request-level cache allocation. It accounts for existing
computed tokens, prefix-cache hits, newly scheduled tokens,
and optional lookahead tokens.

The coordinator estimates the number of required blocks
before allocation. When the full-sequence admission gate
is enabled, allocation is rejected if insufficient free
blocks remain.

KVCacheCoordinator.allocate_new_blocks() delegates
allocation to each cache group's SingleTypeKVCacheManager.

BlockPool.get_new_blocks() retrieves available physical
blocks from the free queue and updates their reference
counts. Cached blocks may be evicted from the cache index
when their physical storage is reused.

### 10.2 Falcon aligned Mamba allocation

MambaManager has a specialized allocation path when
mamba_cache_mode is "align".

The required logical block count is calculated using
ceil(num_tokens / block_size), with adjustments for
speculative blocks.

In this mode, lookahead tokens are excluded from the
Mamba alignment calculation.

Intermediate positions can be represented using null
blocks rather than allocating independent physical state
storage for every logical block.

The manager separately tracks running-state blocks,
partial prefix hits, scratch-block relocation, and
checkpoint blocks.

Consequently, logical block positions should not be
interpreted as a one-to-one count of physical recurrent
state allocations.

### 10.3 Checkpoint retention

MambaManager.cache_blocks() applies the general cache
logic and handles partial-tail checkpoints in align mode.

With sparse retention, intermediate state snapshots
without registered hashes are excluded from the
cached-this-step set.

The observed Falcon A-to-B-to-C experiment retained
the checkpoint at 1664 tokens, while the 832-token
boundary was not registered in the traced request.

This observation is consistent with the source-level
retention-mask validation.

### 10.4 Source references

Installed vLLM 0.34.0 source:

- vllm/v1/core/kv_cache_manager.py
  - get_computed_blocks(): lines 288-350
  - allocate_slots(): lines 401-648

- vllm/v1/core/kv_cache_coordinator.py
  - get_num_blocks_to_allocate(): lines 194-263
  - allocate_new_blocks(): lines 315-348

- vllm/v1/core/single_type_kv_cache_manager.py
  - MambaManager.get_num_blocks_to_allocate(): lines 1697-1800
  - MambaManager.allocate_new_blocks(): lines 1802-1928
  - MambaManager.cache_blocks(): lines 1983-2028

- vllm/v1/core/block_pool.py
  - get_new_blocks(): lines 681-722

These references identify the implementation examined
during the experiments; line numbers are version-specific.
