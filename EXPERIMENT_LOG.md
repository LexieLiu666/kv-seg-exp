# Agent KV Cache 语义分段驱逐实验总账（EXPERIMENT_LOG）

> **最后更新**：2026-12-01（所有表格数字均直接由磁盘 `results.jsonl` / `summary.json` 校验生成）
> **使用约定**：任何新对话、子任务或外部模型介入本项目前，请**先通读本文档第 2、4 节**，严禁重复尝试已证伪路线或混用评测口径。

---

## 1. 当前项目状态与冻结基线

- **研究主线**：面向多轮工具调用 Agent（`Qwen3-8B`）的**语义边界对齐 KV Cache 驱逐**，并用**纯标量模型无关不变量轻量 MLP**（5.3K 参数、`<0.05 ms`、跨架构/跨维度零样本迁移）彻底替代拖慢 56% 耗时的外置 CPU Embedding 模型。
- **核心代码目录**：`/mnt/docker-data/liuxiaoyu/kv_seg_exp/`
  - KV 驱逐与基线实现：[kv_eviction.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/kv_eviction.py)（含 `AttentionScoreCollector`、R-KV `compute_rkv_scores`、AgentKV `PhaseQueryBuffer`/`PhaseQueryCollector`）
  - 原生隐状态无 Embedding 切分器：[native_segmenter.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/native_segmenter.py) & 训练脚本 [step2_build_and_train.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/step2_build_and_train.py)
  - 持久化增量 KV 评测引擎（v3）：[run_bfcl_kv_v3.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/run_bfcl_kv_v3.py)、[run_taubench_kv_v3.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/run_taubench_kv_v3.py)、[user_sim_server.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/user_sim_server.py)
- **当前冻结最优版本**：
  - **精度上限参考（老师，含 CPU Embedding）**：`lychee_orig:1024`（`Qwen3-Embedding-0.6B` + 分位数 `Top-20%` + `page_size=0`）→ 双基准 `N=150` 合并 **34.0%**（BFCL `35.0%` / Airline `32.0%`），显著击败 ChunkKV / Turn / Episode / R-KV。
  - **零 Embedding 冻结冠军（学生，已设为默认权重）**：**`47D native_mlp`**（[invariant_mlp_v3_47d_qwen3_8b.pt](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/invariant_mlp_v3_47d_qwen3_8b.pt)，5,313 参数，`page_size=0`）→ BFCL `N=100` **33.0%**（零 Embedding 第一，提速 **35.4%** 反超 Full KV，跨 4 异构/异维模型零样本迁移 AUC `0.76–0.81`）。

---

## 2. 评测协议与工程红线（防踩坑必读）

1. **核心统一超参（v3 评测底座）**：
   - 模型：`/mnt/docker-data/liuxiaoyu/models/Qwen3-8B`（36 层全注意力，8 KV heads，`head_dim=128`，bf16，SDPA，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
   - 采样：`--enable-thinking --temperature 0.6 --top-p 0.95 --top-k 20 --seed 42`
   - 压缩调度：`--compact-interval 128 --decode-recent-protect 128 --hist-budget 1024 --think-lifecycle none`
   - `tau-bench` 用户模拟器：`user_sim_server.py`（Qwen3-8B，`enable_thinking=False`，`temperature=0.0`，端口 `18960`，需独立占用 1 张 GPU）
2. **⚠️ 红线 1：BFCL `--max-steps-per-turn 10` vs `20` 严禁混表！**
   - 已跑完的 [v3_bfcl_lc_n100_200](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_bfcl_lc_n100_200) 全部 100 题基线与消融均是在 **`--max-steps-per-turn 10`** 下跑的（10 策略同口径公平）。
   - 目前源码 [run_bfcl_kv_v3.py:1747](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/run_bfcl_kv_v3.py#L1747) 已将默认值改为官方标准 **`20`**。
   - **硬规定**：往 `v3_bfcl_lc_n100_200` 做 100 题对比时必须显式加 `--max-steps-per-turn 10`；做全量 200 题或后 100 题官方 20 步盲测时必须开**全新输出目录**，严禁用 20 步 `--resume` 拼接 10 步旧结果！
3. **⚠️ 红线 2：`--resume` 同名目录防污染**：换权重/改逻辑重跑同一策略名时，必须换新输出目录或先备份清理旧 `results*.jsonl`。
4. **⚠️ 红线 3：硬件显存与速度隔离（RTX 4090 24GB vs RTX 5090 32GB）**：
   - **RTX 4090 (24 GB)** 严禁用于 BFCL `multi_turn_long_context`（`TradingBot` 单轮 Prefill 达 35K–67K tokens，5090 峰值已冲至 28–31 GB，4090 会大面积 OOM），且 4090 耗时/吞吐（慢 1.5–1.8×）严禁混入 5090 速度对比表。
   - **RTX 4090 (24 GB)** 可安全用于 `tau-bench`（峰值 18–21 GB）、`user_sim_server.py`、离线特征提取与小模型迁移测试。
5. **⚠️ 红线 4：禁止单次打包两个未验证新变量去陌生 benchmark 盲跑**：新改动必须先在有完整参照系的熟悉基准（BFCL 100）做单变量验收，达标冻结后再上陌生盲测集。
6. **⚠️ 红线 5：只读目录保护**：绝不修改 `/mnt/docker-data/liangke/`（交接历史目录）及 `/mnt/benchmark-data/`。

---

## 3. 已完成实验全景主表（全部磁盘校验）

### 3.1 BFCL v3 `multi_turn_long_context`（`N=100` 分层采样，`--max-steps-per-turn 10`，`hist_budget=1024`）
结果目录：[runs/v3_bfcl_lc_n100_200](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_bfcl_lc_n100_200)（另 `v5_46d` 在 [runs/v3_bfcl_lc_n100_200_v5_46d](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_bfcl_lc_n100_200_v5_46d)）

| 类别 | 策略 | 通过率 (`N=100`) | OOM | 平均 KV | 峰值 KV | 平均段数 | 总耗时 (5090) | `lychee_orig` 对标 (McNemar `p`) | `47D native_mlp` 对标 (`p`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **老师** | **`lychee_orig_1024`**（CPU Emb 语义分段） | **35.0%** (35/100) | 1 | 5,263 | 14,582 | 5.67 | 9,099 s | — | `+11/-13` (`0.8388`) |
| **冻结学生** | **`native_mlp_1024`**（**47D + `pg0`**，零 Emb） | **33.0%** (33/100) | 2 | 5,218 | 13,844 | 6.68 | **5,876 s (-35%)** | `+13/-11` (`0.8388`) | — |
| 外部基线 | `token_1024`（SnapKV/H2O 类） | 31.0% (31/100) | 1 | 5,125 | 13,911 | 0.99 | 5,841 s | `+9/-5` (`0.4240`) | `+10/-8` (`0.8145`) |
| 外部基线 | `agent_kv_1024`（AgentKV 四阶段查询池） | 29.0% (29/100) | 1 | 5,382 | 13,910 | 0.99 | 5,565 s | `+13/-7` (`0.2632`) | `+15/-11` (`0.5572`) |
| 外部基线 | `full`（全量不驱逐，2× KV 显存） | 28.0% (28/100) | **6** | **10,688** | 14,769 | 0.94 | 6,432 s | `+17/-10` (`0.2478`) | `+14/-9` (`0.4049`) |
| 外部基线 | `episode_1024`（粗粒度 Episode） | 26.0% (26/100) | 1 | 5,252 | 14,870 | 2.87 | 8,301 s | `+12/-3` (**`0.0352`** ✅) | `+16/-9` (`0.2295`) |
| 外部基线 | `turn_1024`（Turn 级） | 23.0% (23/100) | 1 | 5,337 | 14,913 | 0.99 | 6,751 s | `+15/-3` (**`0.0075`** ✅) | `+16/-6` (`0.0525`) |
| 外部基线 | `fixed_chunk_1024_mean`（ChunkKV 128-tok 定长） | 23.0% (23/100) | 1 | 5,462 | 14,287 | 0.99 | 6,655 s | `+17/-5` (**`0.0169`** ✅) | `+17/-7` (`0.0639`) |
| 外部基线 | `r_kv_1024`（R-KV, `λ=0.1`） | 16.0% (16/100) | 1 | 5,309 | 13,915 | 0.99 | 5,712 s | `+25/-6` (**`0.0009`** ✅) | `+23/-6` (**`0.0023`** ✅) |
| 消融（淘汰） | `sem_a_1024`（巨型 Tool 解耦 + `<think>` 回收） | 34.0% (34/100) | 1 | 4,981 | 13,867 | 4.57 | 7,658 s | `+12/-11` (`1.0000`) | `+10/-11` (`1.0000`) |
| 消融（淘汰） | `native_mlp_51d_rolebug_1024`（旧 51D 含稀有 role） | 29.0% (29/100) | 2 | 5,232 | 14,153 | 5.59 | 5,947 s | `+15/-9` (`0.3075`) | `+8/-4` (`0.3877`) |
| 消融（淘汰） | `sem_ab_1024`（+ 固定 `Top-16` + 角色先验） | 24.0% (24/100) | 2 | 4,912 | 13,194 | 4.77 | 8,232 s | `+16/-5` (**`0.0266`** ❌) | `+13/-4` (**`0.0490`** ❌) |
| 消融（淘汰） | `v5_46d_pg0`（46D 去掉 `is_tool` + `pg0`） | 24.0% (24/100) | 1 | 5,317 | 14,230 | 8.80 | 6,175 s | `+17/-6` (**`0.0347`** ❌) | `+12/-3` (**`0.0352`** ❌) |
| 消融（淘汰） | `native_mlp_1024_pg16`（47D + `page_size=16 mean`） | 23.0% (23/100) | 1 | 5,309 | 14,785 | 6.68 | 6,147 s | `+18/-6` (**`0.0227`** ❌) | `+14/-4` (**`0.0309`** ❌) |

---

### 3.2 `tau-bench airline`（`N=50`，官方 `--max-steps 30`，`hist_budget=1024`）及双基准合并（`N=150`）
结果目录：[runs/v3_taubench_airline50](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_taubench_airline50)（全部 0 OOM）

| 策略 | `airline` (`N=50`) | 平均 KV | 平均段数 | 耗时 | **双基准合并 (`N=150`)** | 合并 `lychee_orig` 对标 (`p`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lychee_orig_1024`**（老师） | **32.0%** (16/50) | 4,821 | 9.24 | 5,391 s | **34.0% (51/150)** | — |
| `token_1024` | 30.0% (15/50) | 4,840 | 1.00 | 4,106 s | 30.7% (46/150) | `+12/-7` (`0.3593`) |
| **`native_mlp_1024`**（47D 冻结学生） | 26.0% (13/50) | 4,845 | 6.98 | **3,854 s** | **30.7% (46/150)** | `+18/-13` (`0.4731`) |
| `episode_1024` | **32.0%** (16/50) | 4,829 | 2.78 | 5,690 s | 28.0% (42/150) | `+13/-4` (**`0.0490`** ✅) |
| `agent_kv_1024` | 26.0% (13/50) | 4,858 | 1.00 | 3,694 s | 28.0% (42/150) | `+19/-10` (`0.1360`) |
| `full`（全量，1.5–2× KV） | 26.0% (13/50) | 7,378 | 1.00 | 3,056 s | 27.3% (41/150) | `+23/-13` (`0.1325`) |
| `turn_1024` | 26.0% (13/50) | 4,832 | 1.00 | 4,173 s | 24.0% (36/150) | `+20/-5` (**`0.0041`** ✅) |
| `fixed_chunk_1024_mean`（ChunkKV） | 24.0% (12/50) | 4,849 | 1.00 | 4,720 s | 23.3% (35/150) | `+23/-7` (**`0.0052`** ✅) |
| `r_kv_1024`（R-KV） | 26.0% (13/50) | 4,834 | 1.00 | 3,121 s | 19.3% (29/150) | `+30/-8` (**`0.0005`** ✅) |
| *消融：`sem_a_1024`* | *28.0%* (14/50) | 4,745 | 3.32 | 5,297 s | *32.0% (48/150)* | — |
| *消融：`native_mlp_v4_multidom_1024`* | *22.0%* (11/50) | 4,854 | 8.62 | 4,517 s | — | — |

---

### 3.3 `tau-bench retail test` 前 62 题摸底（`--max-steps 30`，`hist_budget=1024`）
结果目录：[runs/v3_taubench_retail115](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_taubench_retail115)

| 策略（`retail_0`–`retail_61`, `N=62`） | 通过率 | `user_stop` | `transfer_human` | `max_steps` | 平均 KV | 耗时 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full`** | **22.6%** (14/62) | 40 | 14 | 8 | 7,891 | 4,247 s |
| `native_mlp_1024_pg16`（当时误带了 `v5_46d` + `pg16`） | **11.3%** (7/62) | 14 | 26 | 22 | 5,338 | 4,656 s |
| `token_1024` | **8.1%** (5/62) | 8 | 36 | 18 | 5,298 | 4,594 s |

- **结论**：`hist_budget=1024` 对 `retail`（平均 `prefix=4,256`，多订单/多规则退换货）极度严酷，`token:1024` 相对 `full` 显著腰斩（`p=0.0215`）；但即便如此高压且背着已被证伪的 `v5_46d + pg16` 负重，语义分段仍领先 `token` +3.2 pp（2 胜 0 负）。后续 `retail` 正式评测应配 `hist_budget=2048`（并可与 `1024` 构成预算曲线）。

---

### 3.4 Step 2：Model-Agnostic Invariant MLP 跨 4 模型零样本迁移（核心创新点）
仅在 `Qwen3-8B`（离线非测试集 `corpus_120.jsonl`，真实老师切分率 `26.6%`）上训练一次，**零训练直接迁移**到另外 3 个不同架构（Full Attention → Hybrid Linear Attention）与不同隐藏维度（4096 → 2560 → 2048）的模型：
报告文件：[step2_offline_report.json](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/step2_offline_report.json) | [step2_v3_47d_cross_model_report.json](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/step2_v3_47d_cross_model_report.json) | [step2_v5_46d_cross_model_report.json](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/step2_v5_46d_cross_model_report.json)

| 目标模型（架构 / 维度） | 传统 4096D 原始 `H_t` MLP | **47D Invariant MLP（冻结，5.3K 参数）** | 46D 去 `is_tool`（淘汰，5.2K 参数） |
| --- | :---: | :---: | :---: |
| **`Qwen3-8B`**（全注意力 / 4096D，源模型） | AUC `0.829` · F1 `0.630` | **AUC `0.807` · F1 `0.531` · cut `22.0%`** | AUC `0.778` · F1 `0.506` |
| **`Qwen3.5-9B`**（混合线性注意力 / 4096D，零样本） | ❌ 崩盘：AUC `0.545` · cut `82.3%` | ✅ **AUC `0.764` · F1 `0.536` · cut `22.4%`** | AUC `0.747` · F1 `0.493` |
| **`Qwen3.5-4B`**（混合架构 / **2560D**，零样本） | ❌ 维度不兼容报错 | ✅ **AUC `0.762` · F1 `0.532` · cut `23.7%`** | AUC `0.742` · F1 `0.518` |
| **`Qwen3.5-2B`**（混合架构 / **2048D**，零样本） | ❌ 维度不兼容报错 | ✅ **AUC `0.770` · F1 `0.550` · cut `22.4%`** | AUC `0.748` · F1 `0.503` |

*(另注：离线探针中单层免训练 `depth_0.67` 原始余弦跳变 `auc_surprise=0.8413, F1=0.616`，可作免训练下界参照。)*

---

## 4. ❌ 已证伪路线与失败经验总账（避坑清单，可直接写进论文消融）

| # | 尝试过的方案 | 实测结果与统计显著性 | 第一性原理根因 | 状态 |
| :---: | --- | --- | --- | :---: |
| **1** | **固定个数 `fixed_topk=16` + 去模板词 + 角色先验（`sem_ab`）** | BFCL 100：`34% → 24%`（`-10 pp`，`p=0.031`；TradingBot `13/25 → 7/25` 腰斩） | **极值统计膨胀（Extreme-Value Bias）**：段落长度跨越 40–35,000 tokens（~1000×），对任意常数 `K`，超长段取 99.95% 极端离群值而短段取 40%–100% 均值，系统性高估垃圾超长工具段、误杀高密度短决策段；且剔除模板词会抹除边界 Attention Sink 摘要信号。必须用**分位数对齐的按比例 `Top-20%`**。 | ❌ 彻底淘汰 |
| **2** | **边界段 `page_size=16` + 页内 `mean` 打分（`pg16`）** | BFCL 100：`33% → 23%`（`-10 pp`，`4胜14负, p=0.0309`） | 因 `compact_interval=128` 小于多数语义段长（300–1000），67% 的驱逐落入边界分支；页内用 `mean()` 把稀疏的 2–3 个高注意力关键实体稀释进周围 13 个低分 JSON 标点，实质退化成了 **ChunkKV（`fixed_chunk:mean = 23.0%`）**。 | ❌ 彻底淘汰 |
| **3** | **46D MLP 删除 `is_tool` 特征（`v5_46d`）** | BFCL 100：`33% → 24%`（`-9 pp`，`3胜12负, p=0.0352`）；离线 4 模型 AUC 全线低于 47D | 去掉 `is_tool` 后，新用户轮次切分率暴跌（`49.6% → 29.1%`），工具返回切分率飙升（`23.3% → 36.2%`），强行拆散了 Agent 轨迹中“助手调用–工具返回”的天然原子对。 | ❌ 彻底淘汰 |
| **4** | **解码期多步窗口平滑 `W=1 → W=8` 影子探针** | 20 题 445 次解码驱逐（[w8_shadow_bfcl20](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/w8_shadow_bfcl20)）：保留集合 Jaccard `0.907`，对原版已对题扰动反大于错题（中位换 `33` vs `23.5` tokens）；第 151 题 `400.0` 仍残缺、第 59 题 `980.0` 反而从留 4/5 变 3/5 | **66.5%（296/445）的 8 步窗口完全困在同一 `<think>` 思考段内**（仅 6 次跨思考边界），平均 8 个思考 query 反而放大了思考链自回归惯性，在 6/10 错题上比 `W=1` 多留 `<think>`、多删 `tool_response`。 | ❌ 止损淘汰 |
| **5** | **巨型 Tool 解耦 + 旧轮 `<think>` 强制隔离回收（`sem_a`）** | BFCL 100：`34%` vs `35%`（`+12/-11, p=1.0`，虽省 42% `empty_turn`、快 15%，但 Travel 掉 3 题）；Airline 50：`28%` vs `32%` | 净收益为负/持平，强行清理旧轮 `<think>` 在多步规划题（Travel / Airline）上丢失隐式推理状态。 | ❌ 淘汰 |
| **6** | **旧 51D MLP 含稀有角色 one-hot + 绝对步数索引** | BFCL 100：`29.0%`（vs 47D `33.0%`）；跨多轮 OOD 切分漂移 | 绝对步数和稀有角色 one-hot 在长轨迹上引发 OOD 偏置；改用对称 `role_changed` + `is_tool`（47D）后立刻涨回 `33.0%`。 | ❌ 已修复替代 |
| **7** | **软配额锚点（`anchor=0.15`）与旧 `--tool-iso-tokens 512`** | v2 20 题测试：`anchor=0.15` 暴跌至 `30%`；`tool_iso=512` 使 `episode` 从 `60% → 55%` | 强行给垃圾旧段保留保底配额挤占高价值段预算。 | ❌ 淘汰 |
| **8** | **直接复现/迁移旧交接 4096D `Qwen3.5-9B` MLP** | `Qwen3.5-9B → Qwen3-8B`：`cut_f1 = 0.000`，`AUC = 0.545–0.614` | 原始隐状态 `H_t` 坐标依赖且不同架构（Hybrid Linear vs Full Attention）空间存在旋转与维度不兼容。 | ❌ 已由 47D 解决 |

---

## 5. ✅ 已沉淀的关键工程修复（切勿回退）

- `BFCL_PROJECT_ROOT` 重定向至 `/mnt/docker-data/liuxiaoyu/kv_seg_exp/bfcl_work`（避开只读数据盘权限报错）并内联 `convert_to_function_call`（免 `tree_sitter` 依赖）。
- Prefill 67K 防 OOM 三件套：`logits_to_keep=1` + 逐 KV-Head 计算注意力分数（`AttentionScoreCollector`）+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- `max_pinned_deduct`：防止单步超长工具返回把之前压缩好的历史预算一次性扣零。
- 滑动窗口不变量特征（`MultiScaleInvariantState`）：用 `W ∈ {1, 2, 4, 8}` 滑动窗口替代依赖上次切点的段中心，实现零闭环暴露漂移（Zero Exposure Drift）。
- 47D/46D 向后兼容加载：[native_segmenter.py](file:///mnt/docker-data/liuxiaoyu/kv_seg_exp/native_segmenter.py) 已支持自动识别 checkpoint 输入维度。

---

## 6. 🧭 下一步高 ROI 推进路线

> 核心原则：**停止在 `hist_budget=1024` 上继续微调小规则**（原版 `lychee_orig` + 冻结 `47D native_mlp` 已达当前框架局部最优），把算力集中到能直接产出论文主图/主表的三项确定性工作：

1. **高优先快检（~45 分钟，双卡 5090）**：在 BFCL `N=100`（`--max-steps-per-turn 10`）上跑紧预算 **`hist_budget=512`**：`47D native_mlp:512` vs `token:512`（验证高压压缩下语义分段对逐 token 的优势是否进一步放大）。
2. **零泄漏大样本盲测（~2.2 小时，双卡 5090）**：在**全新独立目录**跑 BFCL `long_context` 未接触的**后 100 题盲测**（全部策略统一官方 **`--max-steps-per-turn 20`**）：`47D native_mlp:1024` vs `token:1024` vs `full`（视结果决定是否补齐前 100 题 20 步成完整 200 题终表）。
3. **Step 3B 推理引擎真实加速（确定性高收益）**：将 5.3K 参数 `47D native_mlp` + 语义段 KV 回收接入 **SGLang / vLLM** 测真实吞吐（tok/s）、并发与 TTFT/TPOT 加速。
   - *引擎落地避坑提示*：物理页回收**绝不在边界段内用 `pg16 mean`**，应采用「低分旧语义段直接 O(1) 零拷贝整段释放物理页 + 仅对最后 1 个边界段做局部紧缩（拷贝量远小于逐 token 的 AgentKV）」或「整段迟滞水位线释放」。
4. **Step 4 多档预算 Pareto 曲线与 Case Analysis**：用冻结系统扫 `hist_budget ∈ {512, 1024, 2048, 4096}`（含 `tau-bench retail 2048`）收尾。
