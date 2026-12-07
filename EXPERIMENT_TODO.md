# Experiment Backlog & Priority Checklist (`kv_seg_exp`)

> **Core Research Mainline**: Online Semantic-Segment KV Cache Management for Long-Horizon LLM Agents
> (Zero-Embedding, Cross-Architecture 47D Invariant Boundary MLP + Container-Aware Bimodal & Per-Stage Max Semantic-Segment Eviction + Real Serving Engine Zero-KV-Copy Validation).
>
> **Last Updated**: 2026-12-05 (All Core Mainline, Blind-100, Cross-Family, Alignment & P1 Ablation Experiments COMPLETE & FROZEN)

---

## A. Completed Mainline Milestones (100% Verified on Disk)

1. **[DONE] Step 3B Real Official Mini-SGLang Engine Integration, Gate 1 & Gate 2 (Full N=200 BFCL + Aligned Serving Tables)**
   - **Code Integrated (Untouched Official Competitors)**: `external/agentkv/engine/python/minisgl/` (`qwen3.py` 3-depth `{17,23,26}` CUDA-Graph-safe hidden tap, `engine.py` zero-D2H decode accumulator + prefill span pooler, `eviction/semseg.py`, `eviction/manager.py` `MINISGL_ZERO_KV_COPY=1/0` page-table re-indexing + per-stage `max_s` query-ring fusion, `session.py` BPE length-mismatch fix).
   - **Gate 1A + Gate 1B (100% PASSED)** — `runs/step3b_minisgl/gate1_summary_b2048.json`:
     - Gate 1A: `MINISGL_ZERO_KV_COPY=1 vs 0` bit-exact output match (`10/10` zero-copy events, `needed_new_pages=0`, `0.0 MB` copy).
     - Gate 1B: HF v3 vs Mini-SGLang 47D alignment across `14/14` multi-turn messages (`role_match=100%`, `cut_agreement=100%`, `seg_id_match=100%`, `mean_prob_diff=0.0099`).
   - **Real Mini-SGLang BFCL `long_context` Full N=200 (`budget=5120`, `page_size=1`)** — `runs/step3b_bfcl_minisgl/` & `runs/step3b_bfcl_minisgl_blind100/`:
     - **`semseg_bimodal_stageq-5120` (Ours Frozen, `0.0 GB` copy, atomic `<tools>` + single-msg `L_msg>1024` container bimodal + per-stage `max_s`)**: Orig N=100 **`34.0%`** (34/100) + Unseen Blind N=100 **`26.0%`** (26/100) = **Full N=200 `30.0%` (60/200)**!
     - **Full KV (`identity` Orig + true `none` Blind + `none_orig3`)**: Orig `32.0%` (32/100) + Blind `21.0%` (21/100) = **Full N=200 `26.5%` (53/200)** (`B_max=4`).
     - **Official `agentkv-5120`** (per-head copy, `942.8 GB` Orig / `~1.9 TB` Full-200): Orig `25.0%` (25/100) + Blind `21.0%` (21/100) = **Full N=200 `23.0%` (46/200)**.
     - **Zero-Copy `token-5120`** (`0.0 GB` copy): Orig `18.0%` (18/100) + Blind `19.0%` (19/100) = **Full N=200 `18.5%` (37/200)**.
     - **Additional Orig N=100 Controls**: `semseg_bimodal-5120 = 24.0%` (`0.0 GB` copy, lowest `empty_turn=13`), `semseg-5120 = 23.0%` (`0.0 GB`), `semseg_stageq-5120 (flat mean) = 20.0%`, official `rkv-5120 = 20.0%` (`19` genuine `O(L^2)` VRAM OOMs on 34K+ TradingBot tasks at fair `memory_ratio=0.76`), `streamingllm-5120 = 8.0%` (`0.0 GB`).
     - **Exact Paired McNemar on Full N=200**: Ours vs Official `AgentKV` **`26W–12L (+7.0 pp, p=0.0336*)`**; Ours vs Zero-Copy `Token-Attn` **`28W–5L (+11.5 pp, p=0.0001***)`**; Ours vs Full KV `none` **`18W–11L (+3.5 pp, p=0.2649)`**.
   - **Aligned Gate 2 Serving Tables (TRUE `--eviction-plan none`, `B=2048`, Exact Output Tokens)** — `runs/step3b_aligned_gate2/`:
     - `--compact-after-prefill`: TRUE `none` OOMs at `c=8` (`B_max=4`, `c=4: 203.2 tok/s`, `0` compactions); `agentkv-2048` `c=16: 343.1 tok/s` (`28.9 GB` copy); `semseg_bimodal-2048` **`c=16: 376.7 tok/s (+9.8% vs AgentKV, 0.0 MB copy, cpu=11.3 ms)`**; `semseg_bimodal_stageq-2048` `c=16: 310.5 tok/s` (`0.0 MB` copy, `B_max=24 = 6× Full KV`).
     - Official `bfcl.py` Default `--no-compact-after-prefill`: TRUE `none` OOMs at `c=8` (`B_max=4`); `agentkv-2048` `c=16: 297.1 tok/s` (`3.35–9.45 GB` copy); `semseg_bimodal-2048` **`c=16: 324.5 tok/s (+9.2% vs AgentKV, 0.0 MB copy, cpu=12.9 ms)`**; `semseg_bimodal_stageq-2048` `c=16: 281.5 tok/s` (`0.0 MB` copy, `B_max=24`).
   - **20K Long-Context Stall Stress Test (`~19,680` input tok/session, `B=4096`, `memory_ratio=0.72`)** — `runs/step3b_longctx_stress/` & `runs/step3b_aligned_gate2/longctx_*`:
     - TRUE `none`: `c=1: 54.5 tok/s (0.0 MB)`, **`c=4: 0/4 OOM` (`B_max < 4`)**.
     - `semseg_bimodal-4096` (`zkc=1`): `c=8: 197.3 tok/s` (`+3.7%` vs `agentkv 190.3`), `c=4 cpu_p95=35.5 ms` (`2.77×`↓ vs `agentkv 98.3 ms`, `8.16×`↓ vs `zkc=0 290.0 ms`), `0.0 MB` copy (vs `24.70 GB`).
     - `semseg_bimodal_stageq-4096` (`ci=256`, `zkc=1` vs `zkc=0`): `c=4 cpu_p95=54.5 ms` vs `327.4 ms` (`6.0×`↓); `c=8 cpu_p95=51.5 ms` vs `135.2 ms` (`2.6×`↓), `0.0 MB` vs `24.70 GB`.

2. **[DONE] BFCL Full 200 (HF v3, `hist_budget=1024`, 10-step)** — `runs/v3_bfcl_lc_n100_200/bfcl_200_three_split_report.md`
   - Orig N=100: `native_mlp 33.0%` > `token 31.0%` > `full 28.0%`.
   - Blind N=100: `native_mlp 25.0%` = `token 25.0%` (0 OOM) vs `full 27.0%` (16 OOM).
   - Full N=200: `native_mlp 29.0% (58/200, 2 OOM)` > `token 28.0% (56/200, 1 OOM)` (`18W-16L, p=0.8642`) > `full 27.5% (55/200, 22 OOM)`.
   - Domain Diagnostic (BFCL-200): Non-TradingBot (N=150) `native_mlp 27.3% > token 22.0% (+5.3 pp, 17W-9L)`; TradingBot (N=50) `native_mlp 34.0% < token 46.0%`.
   - HF `native_mlp_bimodal:1024` (`tau=512`, Full 200): TradingBot recovered `34.0% -> 40.0% (+6.0 pp, 20/50)`, while `tau=512` slightly over-triggered on Non-TB (`53/200 = 26.5%` overall — confirming why `tau=1024` + atomic `<tools>` in Mini-SGLang is the optimal setting).

3. **[DONE] Non-Qwen Cross-Family Zero-Shot Transfer (`Spark-X2.5-4B`)** — `runs/step2_native_mlp/spark_x25_4b_zeroshot_global_attn.json`
   - Hybrid 3:1 `sliding_attention (w=512)` + `full_attention` architecture (`Spark2_5ForCausalLM`, `hidden=2560`, 36 layers).
   - Snapping taps to global full-attention layers `[19, 23, 27]` + native Spark chat template jumped frozen Qwen3-8B 47D MLP zero-shot transfer from `0.6432 -> 0.6754 AUC` (`eval_ood`, `F1 0.4321`, cut-rate `26.1%` vs true `26.6%`, vs training-free `0.6055`) and `0.6361 -> 0.6990 AUC` (`val`, self-calibrated `0.7104`, `F1 0.4673`, cut-rate `27.8%` vs true `28.1%`, vs training-free `0.5556`).

4. **[DONE] All P1 Reviewer-Defense Ablations & `tau-bench retail 2048`**
   - `fixed_chunk:1024:topk` (BFCL Orig N=100): **`28.0%`** (`+5.0 pp` over mean `23.0%`, still `-5.0 pp` below `native_mlp 33.0%` (`12W-7L`) and `-3.0 pp` below `token 31.0%`).
   - `native_tf:1024` (BFCL Orig N=100): **`27.0%`** (`-6.0 pp` below `native_mlp 33.0%`, `13W-7L` — proving why the 5.3K MLP prevents closed-loop cut-rate drift).
   - `tau-bench retail` full 115 tasks (`hist_budget=2048`, 4 GPUs) — `runs/v3_taubench_retail_2048/`: `full = 20.0% (23/115)`, `token_2048 = 13.9% (16/115)`, `native_mlp_2048 = 13.0% (15/115)` (`6W-7L, p=1.0000`, statistically tied on retail 2048).

5. **[DONE] Camera-Ready Figures & Summary Tables Refreshed**
   - `generate_paper_figures.py` regenerated all 6 figures (`fig1..fig6.{png,pdf}`) + `paper_figures/summary_tables.md`.

---

## B. Optional Post-Freeze Future Extensions (Non-Blocking for Submission)

| Priority | Extension | Notes |
| :---: | :--- | :--- |
| **Optional** | Batched 4-stage `max_s` kernel optimization | Fuse the 4 per-stage `query_ring` reads in `semseg_bimodal_stageq` into 1 batched tensor op to close the `34.9 ms -> ~12 ms` selection latency gap with `semseg_bimodal`. |
| **Optional** | Cross-Model E2E BFCL on `Qwen3.5-9B` / `Spark-X2.5-4B` | Offline zero-shot transfer across 5 models (`Qwen3-8B`, `Qwen3.5-{9B,4B,2B}`, `Spark-X2.5-4B`) is already complete; E2E BFCL on a second model is optional camera-ready icing. |

---

## C. Closed Engineering & Paper Hygiene Rules

- **Strict Mechanism Separation**: Always separate `page_size=1` Mini-SGLang **Shared-Index Zero-KV-Copy** (where `47D SemSeg + Bimodal + StageQ-max` acts as the *high-accuracy enabler* for zero-copy shared indexing) from the **605-event `block_size=16/32` trace-replay analytical study** (`3.14× -> 1.02×` bloat, `3,526.7 MB/task` hole-fill relocation lower bound).
- **Full KV System Baseline**: Always report `--eviction-plan none` (`0` compactions, `0.0 MB` copy, `B_max=4` at Gate 2, `B_max<4` at 20K) — NEVER report debug `identity`'s dummy copy numbers (`115 ms / 1225 GB`) in system tables.
- **Frozen Method Discipline**: Do NOT drop `is_tool` (`46D`, `-9.0 pp, p=0.0352*`), do NOT retrain the 47D MLP on BFCL/tau-bench (preserve strict WorkBuddy-only OOD training), and do NOT shatter `system <tools>` into token-level eviction (`-14.4 pp` verified forensic failure).
