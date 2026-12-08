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

## 四、RTX 4090（24 GB，远端 `10.77.110.187`）待合账状态
- 4090 侧结果（`BFCL-200` `B=5120`、`B=4096`、`B=8192`、2×2×2 消融、`TP=2 Full KV`、`A2 4090` 压测）均位于远端机器且基于 `2828fb6` 之前提交运行；待拉取 4090 最终原始日志并评估 `CloseSession` 修复对 `c=1` `BFCL` 的影响后，单独登记于 `4090` 分区（严禁与 5090 混表）。

