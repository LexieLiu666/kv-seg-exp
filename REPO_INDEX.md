# REPO_INDEX — 防混卡权威实验总账（Single Source of Truth）

> **铁律**：
> 1. 严禁把不同 GPU 架构（RTX 4090 24GB vs RTX 5090 32GB）、不同 `prefill_chunk_size` 或不同 `page_size` 的数字拼入同一主表；
> 2. 所有条目必须写清 **6 要素**（`GPU 型号×卡数`、`memory_ratio / KV 池大小`、`prefill_chunk_size`、`page_size`、`Git Commit (exp / engine)`、磁盘绝对/相对路径）；
> 3. `BFCL Blind-100` 已用于多轮方案筛选与消融，论文中须标明为**开发验证分组（dev/val）**；`τ-bench`（`airline 50 + retail 115`，非 `τ²-bench`）与第二基座模型作为独立零接触评测；
> 4. 所有超长 HTTP 400（`>52K`）失败均严格保留在分母中并单独列示触发次数。

---

## 一、核心引擎修复与单测验收记录（RTX 5090 · `kv_seg_exp_p16`）

| 验收项 | GPU / 环境 | Git Commit (`exp / engine`) | 结果 | 关键说明与路径 |
| :--- | :--- | :---: | :---: | :--- |
| CPU 单元测试 + `CloseSession` 回归测试 | CPU (`.venv-minisgl`) | `65101ea / 2828fb6` | **7/7 PASS** | [tests/test_page16_span.py](tests/test_page16_span.py)（含 `test_close_session_resets_query_ring_and_decode_hidden`） |
| Gate 1B Part 1 (CPU 物理 `p16` 跨会话复用) | CPU | `65101ea / 2828fb6` | **PASS** | [tests/test_real_page16_zerocopy.py](tests/test_real_page16_zerocopy.py)（0 B 拷贝、RoPE 与残页续接、`CacheManager` 零泄漏） |
| Gate 1B Part 2 (5090 实机 4 并发真 `p16`) | RTX 5090 ×1 (GPU 2) | `629ab4b / 0b014f6` | **PASS** | `runs/gate1b_page16_acceptance/gate1b_acceptance_summary.json`（32/32 `zero_kv_copy_page_table_p16`、`0.0 MB` 拷贝、`0` 完整性报错、`exact_match_vs_p1=False`） |
| `CloseSession` 跨会话 `query_ring` 泄漏修复实机 NPZ 验收 | RTX 5090 ×1 (GPU 5) | `65101ea / 2828fb6` | **PASS (100% Bit-Exact)** | 修复 [scheduler.py](external/agentkv/engine/python/minisgl/scheduler/scheduler.py) `CloseSessionBackendMsg` 与 [llm.py](external/agentkv/engine/python/minisgl/llm/llm.py) `close_sessions` 未调用 `_free_req_resources(req)` 的上游 Bug；修复后 `r40→r40` 与 `r6(15步)→r40` 在全部 5 次压缩 NPZ 上 `same_keep=True`、`same_logpos=True`，输出 100% 逐字一致 |

---

## 二、RTX 5090（32 GB）实测系统吞吐与长上下文压测总表

### 2.1 新版真 `--page-size 16` 服务压测（`feat/page16-span`）
- **硬件与统一配置**：`RTX 5090 ×1 (GPU 2)`、`memory_ratio=0.88`（实测 KV 池 `81,232` tokens = `11.16 GiB`）、`prefill_chunk_size=4096`、`max_seq_len=32768`、`Git Commit: 629ab4b / 0b014f6`
- **磁盘目录**：`kv_seg_exp_p16/runs/5090_a2_page16_serving/`

#### (a) `table2_cap`（`B=2048`，`compact_after_prefill=True`，5 轮 ~6.5K 逻辑 tokens）
| 方案 | `page_size` | `c=8` 吞吐 (tok/s) | `c=16` 吞吐 (tok/s) | `c=16` 成功率 | `c=16` `cmp_gpu_ms` | `c=16` `cpu_p95` | `c=16` KV 拷贝 | `page16_bloat` | 完整性报错 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none_p16` (Full KV) | 16 | 316.3 | OOM (`0/16`) | `0/16` (`B_max=12`, 332.1) | 0.00 ms | 0.0 ms | 0.0 MB | — | 0 |
| `agentkv-2048_p1` | 1 | 261.8 | 344.5 | 16/16 | 3.63 ms | 21.3 ms | **36,864.0 MB** | 1.950× | 0 |
| `token-2048_p1` | 1 | 298.0 | 399.2 | 16/16 | 0.01 ms | 8.5 ms | 0.0 MB | **2.103×** | 0 |
| `page16_flat_sys_stageq-2048_p1` | 1 | 277.4 | 360.6 | 16/16 | 0.01 ms | 13.1 ms | 0.0 MB | 1.004× | 0 |
| **`page16_flat_sys_stageq-2048_p16`** | **16** | **277.2** | **359.9 (+4.5%)** | **16/16** | **0.01 ms** | **12.8 ms** | **0.0 MB** | **1.004×** | **0** |
| **`page16_flat_sys_obs-2048_p16`** | **16** | **298.8** | **397.4 (+15.4%)** | **16/16** | **0.01 ms** | **9.3 ms** | **0.0 MB** | **1.004×** | **0** |

#### (b) `table2_nocap`（`B=2048`，官方默认 `--no-compact-after-prefill` 口径）
| 方案 | `page_size` | `c=8` 吞吐 (tok/s) | `c=16` 吞吐 (tok/s) | `c=16` 成功率 | `c=16` `cmp_gpu_ms` | `c=16` `cpu_p95` | `c=16` KV 拷贝 | `page16_bloat` | 完整性报错 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none_p16` (Full KV) | 16 | 313.4 | OOM (`0/16`) | `0/16` (`B_max=12`, 332.1) | 0.00 ms | 0.0 ms | 0.0 MB | — | 0 |
| `agentkv-2048_p1` | 1 | 267.5 | 346.6 | 16/16 | 8.86 ms | 21.7 ms | **13,248.0 MB** | 2.106× | 0 |
| `token-2048_p1` | 1 | 294.7 | 393.2 | 16/16 | 0.01 ms | 8.2 ms | 0.0 MB | **2.060×** | 0 |
| **`page16_flat_sys_stageq-2048_p16`** | **16** | **274.1** | **360.7 (+4.1%)** | **16/16** | **0.01 ms** | **12.6 ms** | **0.0 MB** | **1.005×** | **0** |
| **`page16_flat_sys_obs-2048_p16`** | **16** | **293.9** | **390.8 (+12.8%)** | **16/16** | **0.01 ms** | **8.6 ms** | **0.0 MB** | **1.005×** | **0** |

#### (c) `longctx_b4096`（`B=4096`，6 轮 ~20K 逻辑 tokens）
| 方案 | `page_size` | `c=1` 吞吐 | `c=4` 吞吐 | `c=8` 吞吐 | `c=8` `cmp_gpu_ms` | `c=8` `cpu_p95` | `c=8` KV 拷贝 | `page16_bloat` | 完整性报错 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none_p16` (Full KV) | 16 | 46.4 | OOM (`0/4`) | — (`B_max=1`) | 0.00 ms | 0.0 ms | 0.0 MB | — | 0 |
| `agentkv-4096_p1` | 1 | 48.5 | 111.3 | 142.2 | 5.80 ms | 22.0 ms | **46,080.0 MB (46.08 GB)** | 2.433× | 0 |
| `token-4096_p1` | 1 | 51.3 | 116.9 | 151.1 | 0.01 ms | 9.8 ms | 0.0 MB | **3.008×** | 0 |
| `page16_flat_sys_stageq-4096_p1` | 1 | 50.8 | 113.6 | 146.4 | 0.01 ms | 22.2 ms | 0.0 MB | 1.002× | 0 |
| **`page16_flat_sys_stageq-4096_p16`** | **16** | **50.9** | **113.4** | **145.7 (+2.5%)** | **0.01 ms** | **13.1 ms** | **0.0 MB** | **1.002×** | **0** |

### 2.2 真 `--page-size 16` 紧 KV 池散落 `token` 物理页钉死并发墙实测（GPU 1）
- **硬件与统一配置**：`RTX 5090 ×1 (GPU 1)`、`memory_ratio=0.68`（实测 KV 池 `36,384` tok，约匹配单张 24 GB 4090 / 多租户紧池）、`prefill_chunk_size=4096`、`max_seq_len=32768`、`Git Commit: 0d720bb / d7ac28d`、`step3b_p16_oom_wall_bench.py`
- **磁盘目录**：`kv_seg_exp_p16/runs/5090_p16_oom_wall/`

| 负载 | 方案（`page_size`） | 实测保留物理 tok/会话 | 实测并发墙 `B_max` | 峰值吞吐 (tok/s) | KV 拷贝量 | 完整性报错 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`longctx` (`20K, B=4096`)** | `none_p16` (`p16`) | ~19K | `1` (`c=2` OOM) | 46.3 | 0.0 MB | 0 |
| | `token_p16_pinned-4096` (`p16`) | `11,323` (`2.76×`) | **`2`** (`c=3` OOM) | 75.4 | 0.0 MB | 0 |
| | `agentkv-4096` (`p1`) | 4,096 (`1.00×`) | `7` (`c=8` OOM) | 134.1 | **10.9–25.9 GB** | 0 |
| | **`page16_flat_sys_stageq-4096` (`p16`)** | **`4,089` (`1.00×`)** | **`7`（3.5× vs `token_p16`）** | **136.6 (+81.2%)** | **0.0 MB** | **0** |
| **`med` (`6.5K, B=2048`)** | `none_p16` (`p16`) | ~6.5K | `4` (`c=6` OOM) | 205.0 | 0.0 MB | 0 |
| | `token_p16_pinned-2048` (`p16`) | `4,272` (`2.09×`) | **`6`** (`c=8` OOM) | 217.0 | 0.0 MB | 0 |
| | `agentkv-2048` (`p1`) | 2,048 (`1.00×`) | `≥16` | 324.4 (`c=14`) | **9.2–20.2 GB** | 0 |
| | **`page16_flat_sys_stageq-2048` (`p16`)** | **`2,039` (`1.00×`)** | **`≥16`（≥2.7× vs `token_p16`）** | **339.4 (+56.4%)** | **0.0 MB** | **0** |

### 2.3 旧版 `main` 5090 `Table 2B` 归档对照（用于证明去掉 47D hidden-tap 的真实加速收益）
| 实验目录 | GPU×卡数 | `memory_ratio` | `chunk_size` | `page_size` | Commit (`exp / engine`) | 关键结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/5090_gate2_v2_opt_nocap_b2048` | RTX 5090 ×1 | 0.75 | 0 | 1 | `a716958 / 9b16f22` | `c=16`: `agentkv 299.8`, `token 335.8`, 旧 47D `semseg_bimodal_stageq 294.4`（略慢于 `agentkv`；砍掉 47D 后新版反超 `agentkv` +4.1%~12.8%） |

---

## 三、RTX 5090（32 GB）实测任务精度总表

### 3.1 `BFCL multi_turn_long_context` Full KV 上界（RTX 5090）
| 子集与目录 | GPU×卡数 | `memory_ratio` (KV 池) | `chunk_size` | `page_size` | Commit (`exp / engine`) | 总分 | `TradingBot` | `Non-TB` | HTTP 400 (`>52K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Orig-100` (`/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/5090_clean_orig100_none_c1/none_c1`) | RTX 5090 ×1 | 0.94 (94,659 tok) | 4096 | 1 | `a716958 / 9b16f22` | **34/100 (34.0%)** | 10/25 (40.0%) | 24/75 (32.0%) | 2 题 (`113, 119`) |
| `Blind-100` (`/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/main_bfcl_blind100_demoteonly_b2048/none_blind100_c1`) | RTX 5090 ×1 | 0.78 (58,779 tok) | 0 | 1 | pre-`a716958` / post-RoPE-fix | **32/100 (32.0%)** | 15/25 (60.0%) | 17/75 (22.7%) | 2 题 (`117, 138`) |

> 注：以上两条均在 RTX 5090 上测得，且 `Orig-100` 与 `Blind-100` 的 `prefill_chunk_size` 分别为 `4096` 与 `0`，仅作 5090 Full KV 参考上界，不可直接与 4090 `BFCL-200` 混表。

### 3.2 `τ-bench`（`airline` 5 题 `[0,1,12,20,29]` + `retail` 5 题 `[6,40,45,70,75]`）干净试点验收（修复 `CloseSession` 后）
- **硬件与统一配置**：`RTX 5090 ×1 / arm`（GPU 3 为离线 `user_sim_server.py` `Qwen3-8B` 非思考模式 `temp=0.0`，单次调用均值 `1.18s–1.75s`，仅占总耗时 ~10%–15%）、`memory_ratio=0.88`、`prefill_chunk_size=4096`、`max_seq_len=52000`、`c=1`、`temp=0.0`、`B=6144`（`airline L_sys=3849 -> 62.6%`，`retail L_sys=4256 -> 69.3%`，100% 对称保护 `wiki + <tools>`）
- **磁盘目录**：`kv_seg_exp_p16/runs/5090_taubench_pilot5_b6144_clean/`（`none` 在 `5090_taubench_pilot5_b5120/`）

| 方案 | `page_size` | Commit (`exp / engine`) | `airline` (5 题) | `retail` (5 题) | 合计 (10 题) | 触发驱逐题数 | 总压缩次数 | 总 KV 拷贝 | `page16_bloat` | 报错 (`integ/sess`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (Full KV) | 16 | `629ab4b / 0b014f6` | 2/5 (40%) | 4/5 (80%) | **6/10 (60%)** | 0/10 | 0 | 0.0 MB | — | `0 / 0` |
| `agentkv_sys-6144` | 1 | `65101ea / 2828fb6` | 1/5 (20%) | 2/5 (40%) | **3/10 (30%)** | 10/10 | 255 | **220.32 GB** | 1.335× | `0 / 0` |
| `page16_flat_sys_stageq-6144` (p1 对照) | 1 | `65101ea / 2828fb6` | 0/5 (0%) | 1/5 (20%) | **1/10 (10%)** | 10/10 | 319 | **0.0 MB** | 1.001× | `0 / 0` |
| **`page16_flat_sys_stageq-6144` (真 p16)** | **16** | `65101ea / 2828fb6` | **0/5 (0%)** | **1/5 (20%)** | **1/10 (10%)** | **10/10** | **331** | **0.0 MB** | **1.001×** | **`0 / 0`** |
| `page16_flat_sys_obs-6144` (真 p16) | 16 | `65101ea / 2828fb6` | 0/5 (0%) | 0/5 (0%) | **0/10 (0%)** | 10/10 | 290 | 0.0 MB | 1.001× | `0 / 0` |

- **作废/诊断留档（勿入论文主表）**：
  - `runs/5090_taubench_pilot5_b5120/`（`none` 除外）与 `runs/5090_taubench_pilot5_b6144/`：均在修复 `CloseSession query_ring` 跨会话泄漏（`2828fb6`）之前运行，且 `B=5120` 在 `retail`（`L_sys=4256`）上仅剩 ~736 历史 token 导致全员（含 `agentkv_sys-5120` `0/10`）首轮思考即历史饿死，仅留作 Bug 法医证据。

### 3.3 `τ-bench airline` 全量 50 题（`test` 0..49）零接触独立评测（RTX 5090）
- **硬件与统一配置**：`RTX 5090 ×1 / arm`（GPU 4/5/6/7/2 并行，GPU 3 为离线 `user_sim_server.py` `Qwen3-8B` 非思考模式 `temp=0.0`，`sim` 占总墙钟 `16.5%–21.0%`）、`memory_ratio=0.88`、`prefill_chunk_size=4096`、`max_seq_len=52000`、`c=1`、`temp=0.0`、`system_prefix_tokens=3849`（`L_sys/6144=62.6%`，`L_sys/8192=47.0%`，100% 对称保护 `wiki + <tools>`）
- **Git Commit (`exp / engine`)**：前 37–47 题运行于 `37ec65e / 2828fb6`，断连后 `--resume` 收尾 3–13 题运行于 `0d720bb / d7ac28d`（两版本间仅新增未参与本表的 `token_p16_pinned` 计划，5 条参测路径代码完全一致）
- **磁盘目录**：`kv_seg_exp_p16/runs/5090_taubench_airline50_clean/`

| 方案（GPU） | `page_size` | 全量得分 (`N=50`) | `none≤6144` (`N=12`) | `none>6144` (`N=38`) | `none>8192` (`N=25`) | 自身超预算题数 (`>B`) | 均/最大逻辑 tok | HTTP 400 (`>52K`) | 续跑段压缩指标（拷贝 / `p16_bloat` / 报错） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` Full KV (GPU 4) | 16 | **12/50 (24.0%)** | 7/12 (58.3%) | 5/38 (13.2%) | 1/25 (4.0%) | 0/50 | 9,119 / 16,331 | 0 | 0 次 / — / `0 / 0` |
| `agentkv_sys-6144` (GPU 5) | 1 | **13/50 (26.0%)** | 8/12 (66.7%) | 5/38 (13.2%) | 2/25 (8.0%) | 33/50 | 9,782 / 32,070 | 0 | 21 次 / **18.14 GB** / `1.152×` / `0 / 0` |
| **`page16_flat_sys_obs-6144` (GPU 6)** | **16** | **12/50 (24.0%)** | **8/12 (66.7%)** | **4/38 (10.5%)** | **1/25 (4.0%)** | **39/50** | 10,033 / 33,726 | 0 | 154 次 / **0.0 MB** / **`1.001×`** / **`0 / 0`** |
| `page16_flat_sys_stageq-6144` (GPU 7) | 16 | **10/50 (20.0%)** | 8/12 (66.7%) | 2/38 (5.3%) | 0/25 (0.0%) | 39/50 | 9,604 / 20,360 | 0 | 146 次 / **0.0 MB** / `1.001×` / `0 / 0` |
| **`page16_flat_sys_stageq-8192` (GPU 2)** | **16** | **12/50 (24.0%)** | **8/12 (66.7%)** | **4/38 (10.5%)** | **1/25 (4.0%)** | **27/50** | 10,487 / 52,026 | 1 (`task 34`) | 497 次 / **0.0 MB** / **`1.001×`** / **`0 / 0`** |

- **配对双侧精确 McNemar 检验（`N=50`）**：
  - `page16_flat_sys_obs-6144 (p16)` vs `none (p16)`：`W-L = 3-3`（共对 9），`p = 1.000`
  - `page16_flat_sys_obs-6144 (p16)` vs `agentkv_sys-6144 (p1)`：`W-L = 2-3`（共对 10），`p = 1.000`
  - `page16_flat_sys_stageq-6144 (p16)` vs `agentkv_sys-6144 (p1)`：`W-L = 0-3`（共对 10），`p = 0.250`
  - `page16_flat_sys_stageq-6144 (p16)` vs `page16_flat_sys_obs-6144 (p16)`：`W-L = 0-2`（共对 10），`p = 0.500`
  - `page16_flat_sys_stageq-8192 (p16)` vs `none (p16)`：`W-L = 2-2`（共对 10），`p = 1.000`；vs `agentkv_sys-6144 (p1)`：`W-L = 1-2`（共对 11），`p = 1.000`
- **关键核查注记**：
  1. 因 `--resume` 重启服务端重置内存压缩计数，`summary_*.json` 的压缩次数/拷贝量仅反映最后 3–13 题的续跑段（其中 `agentkv_sys-6144` 仅 2 题触发压缩就拷贝了 `18.14 GB`，而三路 `page16` 合计 797 次整页压缩全部为 `zero_kv_copy_page_table_p16`、`0.0 MB` 拷贝、`page16_bloat=1.001×`、`0` 完整性错误）。
  2. `task 42`（`<6144` 未触发驱逐）上 4 路压缩方案（含 `p1` 与 `p16`）全部精确输出 `5,009 tok` 且 `valid=True`，而 `none` 因启用 `RadixCache` 前缀复用产生微小数值分支走到 `6,015 tok` (`valid=False`)；其余全部 6 个分歧题均发生在 `>6144` 触发驱逐区。
  3. 在独立零接触基准上，**更简单且服务吞吐更高（`397.4 tok/s`）的单阶段 `page16_flat_sys_obs-6144` 以 `12/50` 持平 Full KV、仅差 `agentkv_sys-6144` 1 题（`p=1.000`），反而领先 `stageq-6144` 2 题（`12` vs `10`，`p=0.500`）**；`StageQ-max` 跨基准稳定性尚未确立，需待 `retail 115` 及 4090 `tc=0` 核查结果一并定夺。

---

## 四、RTX 4090（24 GB，`10.77.110.187`）实测全量总账（严禁与 5090 混表）

### 4.1 关键引擎修复：FlashInfer `page_size > 1` Decode 路径对齐（`use_tensor_cores=False`）
- **实测根因定位（`RTX 4090 ×1`, `Qwen3-8B`, `BFCL Blind-100`, `B=5120`, `c=1`, `chunk=4096`, `post-2828fb6`）**：
  - 在已合入 `CloseSession` 修复（`2828fb6`）且完全无选择偏置的全量 `Blind-100` 上，开启 FlashInfer FA2 tensor-core decode（默认 `use_tensor_cores=True`）时真 `--page-size 16` 复现显著掉点（`17/100`，`pre-2828fb6` 亦为 `16/100`），而关闭 decode tensor-core（`use_tensor_cores=False`）后立即跃升至 **`31/100 (31.0%)`**（`18W-4L, McNemar p=0.0043`），并完全追平/小幅反超 `--page-size 1` 对照（`28/100`, `8W-5L, p=0.581`）。
  - **独立微基准校验（RTX 4090, `seq_k=5120, page_size=16`）**：`use_tensor_cores=False` 使 `page_size=1` 与 `page_size=16` 在 decode 步达到 **`max|p1 - p16| == 0.000000` 比特级完全一致**，且延迟无回退（`bs=1: 0.015ms vs 0.017ms`、`bs=4: 0.091ms vs 0.087ms`、`bs=8: 0.188ms vs 0.188ms`、`bs=16: 0.364ms vs 0.363ms`）。
  - **代码落点**：[fi.py](external/agentkv/engine/python/minisgl/attention/fi.py) 中 `FlashInferBackend.use_tensor_cores` 在 `page_size > 1` 时默认返回 `False`（仍保留 `MINISGL_FLASHINFER_USE_TENSOR_CORES` 显式覆盖），回归测试见 [tests/test_real_page16_zerocopy.py](tests/test_real_page16_zerocopy.py) `test_flashinfer_page16_defaults_to_cuda_core_decode`。
  - **5090 协同提示**：5090 侧 `τ-bench airline 50` 此前跑在 `page_size=16 + tc=True`；后续 5090 跑 `retail 115`、第二基座模型或复验 `airline 50` 时建议直接 `git pull` 启用该修复。

| `post-2828fb6` 三路同口径验真（`RTX 4090 ×1`, `B=5120`, `c=1`, `chunk=4096`, `memory_ratio=0.94`, `KV 池 ~42,506 tok`） | `page_size` | `use_tensor_cores` | Commit (`exp / engine`) | 总分 (`N=100`) | `TradingBot` (`N=25`) | `Non-TB` (`N=75`) | HTTP 400 (`>52K`) | 续跑段零拷贝 / `p16_bloat` / 完整性报错 | 目录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`page16_flat_sys_stageq-5120` (真 `p16`, 修复后默认)** | **16** | **False** | `37ec65e / 2828fb6` | **31/100 (31.0%)** | **13/25 (52.0%)** | 18/75 (24.0%) | 1 | `1687/1687` / `1.0015×` / `0` | `runs/gate1b_post2828fb6_blind100_b5120_p16_tc0/` |
| `page16_flat_sys_stageq-5120` (`p1` 参照) | 1 | True | `37ec65e / 2828fb6` | **28/100 (28.0%)** | 9/25 (36.0%) | **19/75 (25.3%)** | 1 | `1619/1619` / `1.0015×` / `0` | `runs/gate1b_post2828fb6_blind100_b5120_p1_tc1/` |
| `page16_flat_sys_stageq-5120` (真 `p16`, 旧默认 `tc=True`) | 16 | True | `37ec65e / 2828fb6` | 17/100 (17.0%) | 7/25 (28.0%) | 10/75 (13.3%) | 2 | `1517/1517` / `1.0015×` / `0` | `runs/gate1b_post2828fb6_blind100_b5120_p16_tc1/` |

- **精确双侧 McNemar（`N=100`）**：`p16 (tc=False)` vs `p16 (tc=True)` = `18W-4L (p=0.0043)`；vs `p1 (tc=True)` = `8W-5L (p=0.581)`；vs `token-5120` (`19%`) = `18W-6L (p=0.0227)`；vs `agentkv-5120` (`23%`) = `13W-5L (p=0.0963)`；vs `TP=2 none` (`33%`) = `8W-10L (p=0.815)`。

### 4.2 RTX 4090 真 `--page-size 16` 服务吞吐、长上下文压测与精确 `B_max` 并发墙（A2）
- **硬件与统一配置**：`RTX 4090 ×1 (GPU 0)`、`memory_ratio=0.88`（实测 KV 池 `30,304` tokens）、`prefill_chunk_size=4096`、`max_seq_len=32768`、`max_extend_length=4096`、`Git Commit: d450bfe / 35f99de`
- **磁盘目录**：`runs/a2_page16_serving_4090_v2/`

| 套件 | 方案 | `page_size` | 实测 `B_max` | 代表并发吞吐 (tok/s) | `turn_p95` | `cmp_gpu_ms` | `cpu_p95` | KV 拷贝量 | `page16_bloat` | 完整性报错 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`table2_cap` (`B=2048`)** | `none_p16` (Full KV) | 16 | `4` (`c=8` OOM) | `126.3` (`c=4`) | 6,598 ms | 0.00 ms | 0.0 ms | 0.0 MB | — | 0 |
| | `agentkv-2048_p1` | 1 | `13` (`c=14` OOM) | `219.5` (`c=8`) / `273.6` (`c=13`) | 6,819 ms (`c=13`) | 4.70 ms | 14.8 ms | **16.13 GB (`c=8`)** | 1.965× | 0 |
| | `token-2048_p1` | 1 | `12` (`c=16` OOM) | `234.0` (`c=8`) / `283.0` (`c=12`) | 6,073 ms (`c=12`) | 0.01 ms | 5.0 ms | 0.0 MB | **2.111×** | 0 |
| | `page16_flat_sys_stageq-2048_p1` | 1 | `12+` | `227.0` (`c=8`) / `270.9` (`c=12`) | 6,321 ms (`c=12`) | 0.01 ms | 7.7 ms | 0.0 MB | 1.004× | 0 |
| | **`page16_flat_sys_stageq-2048_p16`** | **16** | **`13` (3.25× vs Full)** | **`227.1` (`c=8`) / `282.4` (`c=13`, +3.2%)** | **6,610 ms** | **0.01 ms (470×)** | **7.7 ms (1.92×)** | **0.0 MB** | **1.004×** | **0** |
| | **`page16_flat_sys_obs-2048_p16`** | **16** | `12+` | **`234.6` (`c=8`) / `283.1` (`c=12`, +8.0%)** | **6,062 ms** | **0.01 ms** | **5.3 ms** | **0.0 MB** | **1.004×** | **0** |
| **`table2_nocap` (`B=2048`)** | `agentkv-2048_p1` | 1 | `12+` | `178.7` (`c=8`) | 9,580 ms | 9.95 ms | 113.7 ms (`c=4`) | 6.91 GB (`c=8`) | 2.099× | 0 |
| | **`page16_flat_sys_stageq-2048_p16`** | **16** | `12+` | **`199.0` (`c=8`, +11.4%)** | **8,957 ms** | **0.01 ms** | **28.5 ms (`c=4`, 4.0×)** | **0.0 MB** | **1.005×** | **0** |
| **`longctx_b4096` (`20K`)** | `none_p16` (Full KV) | 16 | `0` (`c=1` OOM) | — | — | — | — | 0.0 MB | — | 0 |
| | `agentkv-4096_p1` | 1 | `5` (`c=6` OOM) | `88.0` (`c=4`) / `95.8` (`c=5`) | 7,410 ms (`c=5`) | 8.94 ms | 41.9 ms (`c=5`) / 295.4 (`c=1`) | **20.16 GB (`c=4`)** | 2.439× | 0 |
| | `token-4096_p1` | 1 | `4+` (真 `p16` 理论仅 `2`) | `91.1` (`c=4`) | 6,216 ms | 0.01 ms | 34.2 ms | 0.0 MB | **2.989×** | 0 |
| | **`page16_flat_sys_stageq-4096_p16`** | **16** | **`5` (`c=6` OOM)** | **`89.6` (`c=4`) / `97.4` (`c=5`, +1.7%)** | **7,318 ms** | **0.01 ms (894×)** | **36.4 ms (`c=5`) / 82.0 (`c=1`, 3.6×)** | **0.0 MB** | **1.002×** | **0** |

### 4.3 RTX 4090 `BFCL Blind-100`（dev/val）2×2×2 对称因子消融与三档预算曲线（`c=1`, `chunk=4096`, `memory_ratio=0.94`）
- **说明**：除 §4.1 三路 `post-2828fb6` 验真外，下表其余条目均在 `2828fb6` 之前完成（同口径 `c=1`, `chunk=4096`, `max_seq_len=52000`，仅 `TP=2 none` 使用 `RTX 4090 ×2` KV 池 `193,360` tok）。`Blind-100` 已于本轮正式封箱。

| 预算 / 类别 | 方案 | `page_size` | Commit (`exp / engine`) | 总分 (`N=100`) | `TradingBot` (`N=25`) | `Non-TB` (`N=75`) | HTTP 400 (`>52K`) | 总 KV 拷贝 | `page16_bloat` | 目录 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **上界 (`TP=2`)** | `none` Full KV (`RTX 4090 ×2`, `193,360 tok`) | 16 | `5246b6b / 35f99de` | **33/100 (33.0%)** | 14/25 | 19/75 | 2 | 0.0 GB | — | `runs/gate1b_page16_blind100_none_tp2/` |
| **`B=4096`** | `agentkv-4096` | 1 | `629ab4b / 0b014f6` | 21/100 (21.0%) | 6/25 | 15/75 | 1 | 1,580.6 GB | 1.784× | `runs/gate1b_page16_blind100_b4096/` |
| | `page16_flat_sys_stageq-4096` (pre-`tc0`) | 16 | `629ab4b / 0b014f6` | 20/100 (20.0%) | 10/25 | 10/75 | 2 | 0.0 GB | 1.002× | `runs/gate1b_page16_blind100_b4096/` |
| **`B=5120` (基线与 A3)** | `token-5120` | 1 | pre-`7c84ab1` / `9b16f22` | 19/100 (19.0%) | 3/25 | 16/75 | 3 | 0.0 GB | — | `runs/clean_bfcl_blind100_b5120/` |
| | `agentkv-5120` | 1 | pre-`7c84ab1` / `9b16f22` | 23/100 (23.0%) | 4/25 | 19/75 | 1 | ~1.6 TB | — | `runs/clean_bfcl_blind100_b5120/` |
| | `agentkv_stageqmax-5120` (A3) | 1 | `7c84ab1 / 33fb739` | 22/100 (22.0%) | 2/25 | 20/75 | 0 | 1,635.5 GB | 1.689× | `runs/gate1a_page16_blind100_b5120/` |
| | `agentkv_sys-5120` (A3-sys, fixed) | 1 | `629ab4b / 0b014f6` | 25/100 (25.0%) | 11/25 | 14/75 | 1 | 1,678.4 GB | 1.342× | `runs/gate1a_page16_blind100_b5120_fixed/` |
| | `agentkv_sys_stageqmax-5120` (A3-2×2×2, fixed) | 1 | `629ab4b / 0b014f6` | 24/100 (24.0%) | 10/25 | 14/75 | 3 | 1,530.7 GB | 1.336× | `runs/gate1a_page16_blind100_b5120_fixed/` |
| **`B=5120` (整页消融)** | `token_bimodal_stageq-5120` | 1 | `7c84ab1 / 33fb739` | 24/100 (24.0%) | 8/25 | 16/75 | 2 | 0.0 GB | 1.149× | `runs/gate1a_page16_blind100_b5120/` |
| | `page16_flat_obs-5120` (no sys) | 1 | `7c84ab1 / 33fb739` | 14/100 (14.0%) | 3/25 | 11/75 | 1 | 0.0 GB | 1.001× | `runs/gate1a_page16_blind100_b5120/` |
| | `page16_flat_stageq-5120` (no sys) | 1 | `7c84ab1 / 33fb739` | 12/100 (12.0%) | 0/25 | 12/75 | 1 | 0.0 GB | 1.002× | `runs/gate1a_page16_blind100_b5120/` |
| | `page16_span_stageq-5120` (no sys) | 1 | `7c84ab1 / 33fb739` | 19/100 (19.0%) | 6/25 | 13/75 | 2 | 0.0 GB | 1.001× | `runs/gate1a_page16_blind100_b5120/` |
| | `page16_flat_sys_obs-5120` (sys, no StageQ) | 1 | `7c84ab1 / 4c27338` | 23/100 (23.0%) | 8/25 | 15/75 | 1 | 0.0 GB | 1.001× | `runs/gate1a_page16_blind100_b5120/` |
| | `page16_flat_sys_stageq-5120` (pre-`2828fb6`) | 1 | `7c84ab1 / 4c27338` | 29/100 (29.0%) | 10/25 | 19/75 | 1 | 0.0 GB | 1.001× | `runs/gate1a_page16_blind100_b5120/` |
| | **`page16_flat_sys_stageq-5120` (`post-2828fb6`, `tc=False`)** | **16** | `37ec65e / 2828fb6` | **31/100 (31.0%)** | **13/25** | **18/75** | **1** | **0.0 GB** | **1.001×** | `runs/gate1b_post2828fb6_blind100_b5120_p16_tc0/` |
| **`B=8192`** | `agentkv-8192` | 1 | `629ab4b / 0b014f6` | 31/100 (31.0%) | 10/25 | 21/75 | 2 | >120.4 GB* | 1.297× | `runs/gate1b_page16_blind100_b8192/` |
| | **`page16_flat_sys_stageq-8192` (pre-`tc0`)** | **16** | `629ab4b / 0b014f6` | **33/100 (33.0%)** | **11/25** | **22/75** | **2** | **0.0 GB** | **1.001×** | `runs/gate1b_page16_blind100_b8192/` |

*\*注：`B=8192` 因断点续跑，磁盘 `compact_events.jsonl` 仅覆盖续跑段（`agentkv-8192` 仅后 9 题即拷贝 `120.4 GB`）。*

### 4.4 RTX 4090 `BFCL Orig-100`（`B=5120, c=1, chunk=4096, memory_ratio=0.94`）
- **磁盘目录**：`runs/gate1b_page16_orig100_b5120/`（Commit: `5246b6b / 35f99de`，运行于 `2828fb6` 与 `fi.py tc=False` 修复前；同目录中旧版 `agentkv_sys-5120_c1` 为 `0b014f6` 修复前 no-op 产物，严禁引用）
- **合并口径提示**：`Orig-100` 上两路 `page16_*` 跑在 `fi.py tc=False` 修复前（受 `tc=True` `p16` 掉点影响），因此与 `Blind-100` 合并的 `BFCL-200` 对 `page16_*` 仅作保守下界参考，不得当作纯修复后同口径主表引用。

| 方案 | `page_size` | `Orig-100` 总分 | `TradingBot` (`N=25`) | `Non-TB` (`N=75`) | HTTP 400 (`>52K`) | 总 KV 拷贝 | `page16_bloat` | 合并 `BFCL-200` (见上方口径提示) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `token-5120` | 1 | 23/100 (23.0%) | 4/25 | 19/75 | 2 | 0.0 GB | 1.822× | 42/200 (21.0%) |
| `agentkv-5120` | 1 | 24/100 (24.0%) | 6/25 | 18/75 | 2 | **1,707.9 GB** | 1.715× | 47/200 (23.5%) |
| `page16_flat_sys_obs-5120` (pre-`tc0`) | 16 | 22/100 (22.0%) | 8/25 | 14/75 | 5 | 0.0 GB | 1.001× | 45/200 (22.5%, 保守下界) |
| `page16_flat_sys_stageq-5120` (pre-`tc0`) | 16 | 23/100 (23.0%) | 6/25 | 17/75 | 6 | 0.0 GB | 1.001× | 54/200 *(混合 `post-tc0 Blind-100`)* / 52/200 *(混合旧 `p1`)* |

