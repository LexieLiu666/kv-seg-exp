# Auto-Generated Paper Results Summary

Generated directly from on-disk JSON/JSONL artifacts via `generate_paper_figures.py`.

## Table 1: Real Official Mini-SGLang BFCL `long_context` (`budget=5120`, Qwen3-8B, `page_size=1`)

| Plan | Paradigm | Orig N=100 | Unseen Blind N=100 | **Full N=200** | KV Copy (Fresh Blind-100) |
| --- | --- | :---: | :---: | :---: | :---: |
| `identity_c4` | Full KV (mixed ref: Orig `identity` + Blind `none`) | **32.0%** (32/100) | **21.0%** (21/100) | **26.5%** (53/200) | 0.0 GB (`none`) |
| `semseg_bimodal_stageq-5120_c4` | Ours Zero-Copy (47D+Bimodal+StageQ-max) | **34.0%** (34/100) | **26.0%** (26/100) | **30.0%** (60/200) | **0.0 GB** |
| `semseg_bimodal-5120_c4` | Ours Zero-Copy (47D+Bimodal, fast) | **24.0%** (24/100) | — | — | **0.0 GB** |
| `semseg-5120_c4` | Ours Zero-Copy (47D legacy) | **23.0%** (23/100) | — | — | **0.0 GB** |
| `agentkv-5120_c4` | Official AgentKV (per-head copy) | **25.0%** (25/100) | **21.0%** (21/100) | **23.0%** (46/200) | 2.45 TiB (2,507.5 GiB) |
| `rkv-5120_c4` | Official R-KV (per-head copy) | **20.0%** (20/100) | — | — | 19 alloc failures on 34K+ |
| `token-5120_c4` | Zero-Copy Token-Attn | **18.0%** (18/100) | **19.0%** (19/100) | **18.5%** (37/200) | 0.0 GB |
| `streamingllm-5120_c4` | Zero-Copy StreamingLLM | **8.0%** (8/100) | — | — | 0.0 GB |

**Exact Paired McNemar Tests on Real Mini-SGLang Full N=200:**
- `semseg_bimodal_stageq` vs `agentkv-5120_c4` (N=200): **26W–12L** (Δ=+14), exact `p = 0.0336`
- `semseg_bimodal_stageq` vs `token-5120_c4` (N=200): **28W–5L** (Δ=+23), exact `p = 0.0001`
- `semseg_bimodal_stageq` vs `identity_c4` (N=200): **18W–11L** (Δ=+7), exact `p = 0.2649`

## Table 2A: Aligned Gate 2 Serving (`--compact-after-prefill`, `B=2048`, True `none`)

| Plan | c=4 tok/s | c=8 tok/s | c=16 tok/s | c=16 turn_p95 | c=16 cpu_ms | c=16 KV Copy | B_max |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` | 203.2 | OOM | OOM | — | — | — | **4** |
| `agentkv-2048` | 179.2 | 263.1 | 343.1 | 6616ms | 20.1ms | 28874.2 MB | **24** |
| `token-2048` | 196.3 | 286.2 | 387.8 | 5944ms | 9.6ms | 0.0 MB | **24** |
| `semseg_bimodal-2048_zkc1` | 192.1 | 286.2 | 376.7 | 6166ms | 11.3ms | 0.0 MB | **24** |
| `semseg_bimodal_stageq-2048_zkc1` | 172.2 | 247.2 | 310.5 | 7692ms | 34.9ms | 0.0 MB | **24** |
| `semseg_bimodal_stageq-2048_zkc0` | 168.5 | 239.8 | 308.1 | 7373ms | 37.1ms | 28874.2 MB | **24** |

## Table 2B: Official `bfcl.py` Default Gate 2 (`--no-compact-after-prefill`, `B=2048`, True `none`)

| Plan | c=4 tok/s | c=8 tok/s | c=16 tok/s | c=16 turn_p95 | c=16 cpu_ms | c=16 KV Copy | B_max |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` | 204.4 | OOM | OOM | — | — | — | **4** |
| `agentkv-2048` | 180.9 | 262.8 | 297.1 | 10166ms | 26.3ms | 3348.0 MB | **24** |
| `token-2048` | 192.9 | 286.2 | 333.9 | 9250ms | 10.3ms | 0.0 MB | **24** |
| `semseg_bimodal-2048_zkc1` | 190.6 | 278.6 | 324.5 | 9475ms | 12.9ms | 0.0 MB | **24** |
| `semseg_bimodal_stageq-2048_zkc1` | 177.6 | 247.5 | 281.5 | 11176ms | 37.9ms | 0.0 MB | **24** |

## Table 3: HF v3 Controlled Dual-Benchmark (`hist_budget=1024`, Orig N=100 & airline N=50)

| Policy | BFCL Orig N=100 (%) | tau-bench airline N=50 (%) | BFCL MeanKV | BFCL Wall (s) |
| --- | :---: | :---: | :---: | :---: |
| `lychee_orig_1024` | **35.0%** (35/100) | 32.0% (16/50) | 5,263 | 9,099 |
| `native_mlp_1024` | **33.0%** (33/100) | 26.0% (13/50) | 5,218 | 5,876 |
| `sem_a_1024` | **34.0%** (34/100) | 28.0% (14/50) | 4,981 | 7,658 |
| `token_1024` | **31.0%** (31/100) | 30.0% (15/50) | 5,125 | 5,841 |
| `agent_kv_1024` | **29.0%** (29/100) | 26.0% (13/50) | 5,382 | 5,565 |
| `full` | **28.0%** (28/100) | 26.0% (13/50) | 10,688 | 6,432 |
| `fixed_chunk_1024_mean` | **23.0%** (23/100) | 24.0% (12/50) | 5,462 | 6,655 |
| `r_kv_1024` | **16.0%** (16/100) | 26.0% (13/50) | 5,309 | 5,712 |

## Table 4: `tau-bench retail` Full 115 Tasks (`hist_budget=2048`)

| Policy | Accuracy (N=115) | MeanKV | PeakKV |
| --- | :---: | :---: | :---: |
| `full` | **20.0%** (23/115) | 8,513 | — |
| `token_2048` | **13.9%** (16/115) | 6,097 | — |
| `native_mlp_2048` | **13.0%** (15/115) | 6,054 | — |

## Table 5: Non-Qwen Cross-Family Zero-Shot Transfer (`Spark-X2.5-4B`, Global Full-Attn `[19,23,27]` + Native Template)

| Split | Frozen 47D MLP Zero-Shot AUC / F1 / Cut% | Training-Free depth0.67 AUC / F1 / Cut% | True Cut% |
| --- | :---: | :---: | :---: |
| `eval_ood` (852 msgs) | **0.6754** / 0.4321 / 26.1% | 0.6055 / 0.3782 / 37.9% | 26.6% |
| `val` (766 msgs) | **0.6990** / 0.4673 / 27.8% | 0.5556 / 0.3074 / 35.6% | 28.1% |

## Table 6: 605-Event Trace-Replay Analytical Audit (`block_size=16/32`, Separate from Mini-SGLang `page_size=1`)

| Method | Block=16 Bloat | Block=32 Bloat | Min Relocation Lower Bound |
| --- | :---: | :---: | :---: |
| Scattered Token (No-Copy) | **3.14×** | **3.80×** | 0 MB (severe page pinning) |
| Legacy Semantic (`pg0` holes) | 2.03× | 2.40× | 0 MB |
| Discrete Token (Hole-Fill LB) | 1.00× *(relocated)* | 1.00× *(relocated)* | **3,526.7 MB/task** |
| Idealized Whole-Page Oracle (Analytical) | **1.02×** | **1.03×** | **0.0 MB/task** |
