# KV Cache 语义边界与共享索引系统：全对话核心思路提炼与双方向推进指南

> **同步状态（2026-12-07）**：5090 与 4090（`10.77.110.187`）双机已通过私有 GitHub 仓库完成代码双向同步：
> - 根目录仓库 `kv-seg-exp`（`origin/main` @ `0212599`）
> - 引擎仓库 `kv-seg-engine`（`mine/exp/kv-seg-baseline` @ `9b16f22`，不碰官方 `origin`）

本文完整梳理了主对话（`6671d434`）与三条分支对话（`983e8a0d`、`0054c281`、`076050e5`，共 38 轮问答）中的全部实验证据、核心追问与原研究设想、外部审计（含 Codex 逐题复算与仓库底层代码逐行核查）的纠偏结论，提炼出**所有值得尝试的候选方法**及**双方向可执行推进路线**。

---

## 一、全对话逐轮脉络与核心认知演进

把 38 轮问答串起来看，研究思路经历了清晰的四步跃迁——从最初纠结“语义边界为什么不涨分”，一路挖到了真正能发 CCF-A 的底层机制，并最终看清了“拆成两项独立工作、各自做纯粹”的破局点：

### 1. 盘清旧账与指标本质（主对话 Turn 1 + Side Question 1 Turn 1–10）
- **核心追问**：
  1. `12-05` 主表是什么配置、重点得到了什么又有什么硬伤？（SQ1 T1–T2）
  2. “物理 KV 拷贝”到底是什么意思？为什么官方 `AgentKV` 必须拷贝而你不用？对齐 `AgentKV` 官方真实配置后它还要拷贝吗？零拷贝在真实系统里收益到底有多大？（SQ1 T3–T4, T7）
  3. 为什么仓库记录文档严重断更、是否该上 Git 管理？（SQ1 T4–T6）
  4. 为什么 `StageQ-max` 之前做好的 batched 加速和 `page_size=16` 后来没用上？`StageQ` 是不是只在 BFCL 上有效，值不值得留？（SQ1 T8–T9）
  5. 用 24 GB 的 4090 跑实验会不会不准？怎么把实验规范地迁去 `10.77.110.187` 跑？（SQ1 T10–T18）
- **沉淀下来的硬核结论**：
  - **为什么 `AgentKV` 绕不开拷贝**：`AgentKV` 是逐层逐头独立选点（`[Layer, Head, Budget]`），而推理引擎的 `page_table` 是全层全头共用的一维表，数学上无法只改页表，每次压缩必须启动 Triton kernel 搬运全层 K/V 张量。即便严格对齐官方 [bfcl.py](external/agentkv/experiment/runners/bfcl.py#L182-L184) 的 `--no-compact-after-prefill`（Table 2B），`agentkv-2048` 仍需拷贝 **3.35 GB**（单次压缩 CPU 耗时 `26.3 ms`），而共享索引方案始终是 **0.0 MB**。
  - **零拷贝的真实收益边界（不夸大、不踩虚火）**：在 `page_size=1` + 中小上下文下，高端显卡搬运 `2048` token 很快，单纯开关零拷贝端到端吞吐仅差 `~1%`；但在 **20K 长上下文高压下，零拷贝能将 P95 压缩卡顿降低 `2.6× ~ 8.2×`**，更重要的是它是迈向 **`page_size=16/32` 整页物理显存零拷贝回收**的唯一架构前提。
  - **`StageQ-max` 的真实地位**：在 `12-05 16:20` 已在 [semseg.py](external/agentkv/engine/python/minisgl/eviction/semseg.py#L111-L165) 完成了 4 阶段 batched 矩阵乘优化，单次耗时从 `34.9 ms` 压到 **`13.98 ms`**，吞吐（`349.94 tok/s`）反超 `AgentKV`（`345.69 tok/s`），只是没刷新进旧文档。它此前在 LoCoMo / LongMemEval 上没优势，是因为静态聊天问答根本没有 `think → act → tool` 阶段切换，尚未在第二个真正的工具 Agent 基准（如 `tau-bench` / `tau2-bench`）上进 Mini-SGLang 测试。

### 2. 4090 干净口径下的 7 路因果归因（主对话 Turn 2–5 + Side Question 3 Turn 5–8）
在解决了 24 GB 4090 显存适配（`prefill_chunk_size=4096` + [scheduler.py](external/agentkv/engine/python/minisgl/scheduler/scheduler.py) 逻辑长度 `52,000` 与物理页池 `42,506` 解耦）后，跑出了 `Blind-100`（`budget=5120, c=1`，同机同代码无 RoPE bug）最关键的阶梯拆账：

| 实验组（4090 同口径 `Blind-100`, `c=1`） | 粒度与打分机制 | 总分 (`N=100`) | `TradingBot` (`N=25`) | `Non-TradingBot` (`N=75`) |
| :--- | :--- | :---: | :---: | :---: |
| `token-5120` | 共享索引 + 朴素离散 Token | 19.0% | 3 / 25 (12.0%) | 16 / 75 (21.3%) |
| `agentkv-5120`（官方基线） | 逐头离散 Token + 全层搬运 | 23.0% | 4 / 25 (16.0%) | 19 / 75 (25.3%) |
| `token_bimodal_stageq-5120` | 共享离散 Token + `StageQ-max` + `pool7` + 原子 `<tools>` | 24.0% | 8 / 25 (32.0%) | 16 / 75 (21.3%) |
| `semseg_bimodal_stageq-5120` | 47D 语义段（无单段配额上限） | 29.0% | 9 / 25 (36.0%) | 20 / 75 (26.7%) |
| `random_bimodal_stageq-5120` + `epcap` | 消息边界随机段 + `EPISODE_CAP=-1` | 30.0% | 9 / 25 (36.0%) | **21 / 75 (28.0%)** |
| `turn_bimodal_stageq-5120` + `epcap` | 零参数回合段 + `EPISODE_CAP=-1` | 30.0% | 10 / 25 (40.0%) | 20 / 75 (26.7%) |
| `semseg_bimodal_stageq-5120` + `epcap` | **47D 语义段 + `EPISODE_CAP=-1`** | **31.0%** | **12 / 25 (48.0%)** | 19 / 75 (25.3%) |

> [!IMPORTANT]
> **这组表揭示的两条铁律**：
> 1. **两级跃升全部来自「跨阶段包络 + 连续分组与配额上限」**：`19% → 24%`（`+5 pp`）来自 `StageQ-max + 容器保护`；`24% → 30%~31%`（`+6~7 pp`）来自把离散 Token 升级为带首轮配额上限（`EPISODE_CAP`）的消息分组。
> 2. **在短轮次 BFCL 上，细粒度 47D 切点相对 `turn / random` 的净增量极小**：`31% vs 30%`（配对 `5W-4L` / `6W-5L`, `p=1.0`）；且 `Blind-100` 上赢 `AgentKV` 的 `+8` 题全部集中在 35K+ 超长工具容器 `TradingBot`（`12 vs 4`），其余 75 题与逐头 `AgentKV` 持平（`19 vs 19`）。

### 3. 对原研究方案与外部复核的客观校准（Side Question 2 + Side Question 3 Turn 1–4, 9–11 + 源码核查）
把原方案、Codex 逐题复算与本地源码逐行核对后，确立以下 **6 个关键校准**：
1. **早期 HF `Lychee` 表没有作废，可以保留**：RoPE 越界 bug 仅存在于 `12-05` 修复前的 Mini-SGLang，不影响早期 HF v3（`Lychee 51/150 vs 旧 HF Turn 36/150, p=0.0041`；剔除双方 OOM 后的 94 题上 `31/94 vs Full 28/94`）。但代码核查（[run_bfcl_kv_v3.py](run_bfcl_kv_v3.py#L1339-L1395)）显示：旧 HF `turn` 把 `assistant` 和超大 `tool_msg` 硬绑成同一驱逐单元，而 `lychee_orig` 逐条消息独立切分，顺带起到了拆分大工具容器的作用（公平对照应看 `turn_iso`）。
2. **`EPISODE_CAP=-1` 目前的实现仍会在段内“打孔”**：[semseg.py](external/agentkv/engine/python/minisgl/eviction/semseg.py#L354-L380) 对超限段先留 `hdr=24`，其余按单 token `argpartition` 抽取并允许剩余预算回填（512-token 段留 128 token 会碎成 17 段不连续区间）。因此**目前还不能宣称“已消除页内碎片”**，必须在段内改成按 `16-token` 物理页块择优。
3. **整页化存在真实的质量风险（历史磁盘实证）**：在早期 HF `hist_budget=1024`（仅 64 张 16-token 页、无 `StageQ-max`）上，`native_mlp_1024_pg16`（页内 `mean`）从 `33/100` 跌到 **`23/100`**，且磁盘上 `12-04` 跑的 `native_mlp_1024_pg16_max`（页内 `max`）也只拿到 **`25/100`**。说明在 16-token 整页约束下，“1 个关键价格/ID 搭售同页 15 个低价值 token”的稀释与预算税是真实风险，**必须先在 `page_size=1` 下通过整页选页准确率门控，再改底层物理分配器！**
4. **`3.14× vs 1.02×` 回放口径必须纠正**：[step3b_paged_serving_bench.py](step3b_paged_serving_bench.py#L158-L181) 中的 `3.14×` 是用 `rng.choice` 均匀随机删点算出的最坏情况，`1.02×` 是按位置删最早整页的几何下界（同脚本中真实 `legacy_pg0` 为 `2.03×`）。真实 `Shared-Token` 钉死的物理页数必须在真实驱逐轨迹上实测统计。
5. **`turn` 模式在当前引擎里还没关掉 3 层 `hidden_tap`**：[engine.py](external/agentkv/engine/python/minisgl/engine/engine.py#L118) 按 `requires_semantic_segments=True` 统一开启第 `(17, 23, 26)` 层隐状态采集，跑吞吐表前需加 1 行判断对非 47D 计划彻底关闭采集。
6. **严禁跨机器 / 跨 `prefill_chunk_size` 拼表**：所有主表对比必须锁定**同硬件、同 `chunk_size`、同 `c=1`**；4090 上可用 `--tp-size 2` 跑同口径 `Full KV (none)`，系统表则可在 4090 与 5090 上各跑一套独立展示跨两代 GPU 架构泛化。

### 4. 破局共识：拆分为两个独立研究方向 & 给方向一“做减法去堆砌”（Side Question 3 Turn 12–14）
- **为什么要拆成两个独立方向**：实验已证明「共享索引分页 KV 系统」与「47D 语义切分」弱耦合。拆开之后，**方向一零训练、零魔数、跨引擎跨模型通用**，**方向二则能在 20~100 步长程 Agent 上让 47D 跨架构探针名正言顺当唯一主角**。
- **如何消除方向一的“方法堆砌感”并拉开与 `PagedEviction` / `ActKV` 的差异**：
  - `PagedEviction`（EACL 2026）做了静态块级淘汰（不懂多轮 Agent 阶段切换）；`ActKV`（2026）做了 Action 分页压缩（依赖自定义紧缩搬运内核）；
  - 方向一收束成 **2 个第一性原理机制**——**① 跨阶段最大包络评分（`StageQ-max`）** + **② 两级 `Span-to-Page` 有界整页分配**，直击核心问题：**当 KV 必须按 16-token 整页保留或释放以实现 0 KV 搬运时，如何在相同物理页预算下不掉分并显著击败简单整页排序与静态整页淘汰？**

```mermaid
flowchart TD
    Repo["当前仓库资产 (kv_seg_exp)"] --> Split{"弱耦合解耦：拆为两项独立研究"}

    Split --> D1["方向一 (优先收官冲 CCF-A)<br/>分页共享索引零拷贝 Agent KV 服务系统"]
    Split --> D2["方向二 (独立深挖, 语义边界任主角)<br/>47D 跨架构旋转不变探针 x 长程多阶段 Agent"]

    D1 --> M1["机制 1: 跨阶段最大包络 (StageQ-max)<br/>弥补共享一维掩码丧失的头间分工"]
    D1 --> M2["机制 2: 两级 Span-to-Page 整页分配<br/>宏观跨度页配额 + 微观 16-token 页块择优"]
    M1 & M2 --> G1["门控 1A: page_size=1 模拟整页选页生死门<br/>验证相同页预算下不崩且胜过简单整页排序"]
    G1 --> G2["门控 1B: 真实 page_size=16 零拷贝回收<br/>最小复用单测 + BFCL-200 + tau2-bench + 跨模型"]

    D2 --> Asset2["核心底座: 5,313 参数 47D 原生探针<br/>零外部 Embedding / 跨 5 架构零样本迁移"]
    Asset2 --> Gate2["低成本试金石: AppWorld (20-60 步)<br/>先连 Mini-SGLang 测长程 KV 驱逐能否拉开 Turn"]
    Gate2 --> Branch2A["若显著拉开 Turn:<br/>升级为长程跨步语义 KV 管理"]
    Gate2 --> Branch2B["若逐块驱逐仍打平:<br/>转向不破坏 Prefix Cache 的阶段时钟 / 死胡同折叠"]
```

---

## 二、对话中浮现的「值得尝试的候选方法」全景盘点

### A 级：方向一必做高收益方法（直接决定第一篇 CCF-A 成败）

| 编号 | 候选方法 / 实验设计 | 来源轮次 | 解决什么核心问题 & 预期效果 | 代码落点与工程成本 |
| :---: | :--- | :--- | :--- | :--- |
| **A1** | **两级 `Span-to-Page` 有界整页分配**（四合一减法重构） | SQ3 T11, T13 | 用「宏观消息跨度统一页配额上限（如 `budget/4`）+ 跨度内按 `16-token` 整页块（页内 `top-k/max` 防稀释）择优」替代 `tau=1024` 特判、`pool7` 和段内单 token 打孔的 `EPISODE_CAP`，消除方法堆砌感并原生支持 `page_size=16` 零拷贝整页释放。 | [semseg.py](external/agentkv/engine/python/minisgl/eviction/semseg.py#L290-L384) + [manager.py](external/agentkv/engine/python/minisgl/eviction/manager.py#L55-L199)（先在 `page_size=1` 验证选页准确率，过关再接 [cache.py](external/agentkv/engine/python/minisgl/scheduler/cache.py#L16-L106) 真大页！） |
| **A2** | **真实 `page_size=16` 三方高并发端到端压测**（`AgentKV` vs `Shared-Token` vs `Ours`） | 主对话 T1, T5; SQ3 T1, T9 | 实测真实驱逐策略的页钉死膨胀与最大并发 `B_max`、吞吐、P95 延迟（在 24 GB 4090 上天然受限，后续可在 5090 补测第二代 GPU 架构对照）。 | 基于 A1 + [step3b_paged_serving_bench.py](step3b_paged_serving_bench.py)（约 **1 天**） |
| **A3** | **对称交叉消融：`Per-Head AgentKV + (StageQ-max + Span)`** | SQ3 T2 | 堵死审稿人质疑“涨分只是打分技巧、和共享索引无关”，证明共享一维索引可无损替代逐头拷贝。 | [stageq.py](external/agentkv/engine/python/minisgl/eviction/stageq.py) / [__init__.py](external/agentkv/engine/python/minisgl/eviction/__init__.py)（**半天**） |
| **A4** | **关闭非 47D 模式的 `hidden_tap` + 刷新官方默认口径吞吐表（Table 2B）** | SQ1 T4, T8; SQ3 T11 | 修复 `turn` 模式误开 `(17,23,26)` 层隐状态采集的问题；用已优化的 batched `StageQ-max` 补跑 `--no-compact-after-prefill` 对齐吞吐表。 | [engine.py](external/agentkv/engine/python/minisgl/engine/engine.py#L118) 改 1 行 + 跑 [step3b_aligned_gate2.py](step3b_aligned_gate2.py)（**2 小时**） |
| **A5** | **将 `tau-bench / tau2-bench`（`airline` + `retail`）接入 Mini-SGLang + 多预算曲线** | SQ1 T9; SQ3 T5, T9 | 打破“只在 BFCL `TradingBot` 大 JSON 上赢 `AgentKV`”的质疑；可复用官方 [tau2.py](external/agentkv/experiment/runners/tau2.py) 或改造 [run_taubench_kv_v3.py](run_taubench_kv_v3.py)，并扫合理多预算档（`3072 / 5120 / 8192`）。 | **1~1.5 天** |
| **A6** | **同硬件 Full KV 上界（4090 `TP=2` + YaRN / `≤40K` 分层）与第 2 基座模型验证** | 主对话 T1, T5; SQ1 T2; SQ3 T5, T14 | 杜绝跨机拼表；补 1 个非 `<think>` 模型（如 `Llama-3.1-8B-Instruct` 或 `Qwen3-14B/32B`）验证零训练即插即用，并在论文中点明对 **DeepSeek MLA 共享潜变量 `c_KV`** 的天然兼容性。 | 现有脚本传参即可（**1~1.5 天**） |

### B 级：连接方向一与方向二的「一石二鸟」试金石

| 编号 | 候选方法 / 实验设计 | 来源轮次 | 解决什么核心问题 & 预期效果 | 代码落点与工程成本 |
| :---: | :--- | :--- | :--- | :--- |
| **B1** | **将 `AppWorld`（20~60 步跨应用代码 Agent）直连 Mini-SGLang 对比 `47D` vs `Turn` vs `Random`** | SQ3 T9, T11, T12 | 最低成本检验长程多阶段假说：若 `47D` 在 20~60 步任务上显著拉开 `turn`，语义边界在长程 KV 压缩上大有可为；若仍打平，方向一多拿第 3 基准，方向二彻底转向非逐块驱逐机制。 | 新写轻量 OpenAI 客户端适配（**1.5~2 天**） |
| **B2** | **长程工具轨迹离线注意力相变与 $\Delta\text{AUC}$ 快筛（Gate 1 诊断）** | 主对话 T1 | 离线测跨 `47D` 边界时下一步 `act` Top-k 注意力集合 Jaccard 突变率及控制 `recency + 累积注意力 + role` 后的 $\Delta\text{AUC}$。 | 离线分析脚本（**半天**） |

### C 级：方向二专属候选方法（围绕语义边界深挖第二篇工作时启用）

| 编号 | 候选方法 / 实验设计 | 来源轮次 | 解决什么核心问题 & 预期效果 | 备注与避坑提示 |
| :---: | :--- | :--- | :--- | :--- |
| **C1** | **把语义边界作为「压缩/重估时钟（Boundary-as-Clock）」与失败试错分支整体降级** | 主对话 T1; SQ3 T9, T10 | 在 `47D` 检测到子任务阶段切换时触发阶段级重估，对已完成旧阶段内部的 `<think>` 与失败试错中间态优先降级回收，且全程在 KV 索引层操作、**不破坏引擎 Prefix Cache**。 | 避开 `CommitKV` 结构化字段覆盖叙事，聚焦无显式标记的多步试错阶段识别。 |
| **C2** | **47D 跨架构探针特征升级：注意力流不变量 + 固定语义锚点相对表示** | SQ3 T9 (问题 4) | 在 [native_segmenter.py](native_segmenter.py) 基础上加入依然 100% 旋转不变的：① 跨段注意力集中度与熵；② 32~64 条通用 Agent 行为锚点句预编码相对余弦。 | 本地现成有 6 个异构模型（`Qwen3-8B`、`Qwen3.5-9B/4B/2B`、`Spark-X2.5-4B/1.7B`）可做零样本迁移评测。 |
| **C3** | **HF 早期发现的严格闭环复验：冻结 `lychee_orig` 老师 vs 拆大工具的 `turn_iso`（Blind-100）** | SQ3 T11 | 检验外置 Embedding 老师在公平拆大工具对照下是否捕捉到了 47D 学生丢失的语义信息。 | 仅在方向二立项需要时跑。 |

> [!WARNING]
> **明确不再投入算力的 5 条已证伪路线（均已核对 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md#L114-L123) 与磁盘记录）**：
> 1. **固定个数 `fixed_topk=16` + 去模板词 + 角色先验（`sem_ab`）与强制回收旧 `<think>`（`sem_a`）**：已在 `11-30` 证伪（`sem_ab` 因超长段极值统计膨胀导致 BFCL `34% → 24%, p=0.031`；`sem_a` 在 Airline 掉 4 pp），段落打分必须保留分位数对齐的按比例 `Top-20%`。
> 2. **整页块内简单 `mean` 聚合打分（`pg16_mean`）**：在早期 HF `hist_budget=1024` 上从 `33% → 23%`（`-10 pp`），甚至无 `StageQ-max` 的 `pg16_max` 也掉到 `25%`（`-8 pp`）——整页化必须先过选页准确率门控。
> 3. **把离线回放的 `3.14×` 当作真实 `Shared-Token` 页膨胀定论**：那是均匀随机删点模拟，必须实测真实驱逐策略的页钉死数。
> 4. **段级模拟混合精度量化（BF16/INT4/INT2）与静态 QA（LoCoMo / LongMemEval）段头绑定/折叠**：均与语义边界解耦（连 Oracle 边界都与 `Pure_Turn` 打平 `±0.6 pp`）。
> 5. **在 `BFCL` 短对话上继续微调 `47D` 阈值或 `EPISODE_CAP` 比例**：只会陷入测试集噪声过拟合。

---

## 三、双机协同执行路线（按严格门控推进）

### 第 0 步：代码同步完成 & 建总账（已完成双机 GitHub 同步）
- 双机代码已通过 `kv-seg-exp`（`origin/main`）和 `kv-seg-engine`（`mine/exp/kv-seg-baseline`）统一。
- 后续每次改完代码先 commit + push，另一台直接 pull；建议在脚本的 `summary.json` 中自动记录当前 `git commit hash` 并维护单一权威总账 `REPO_INDEX.md`。

### 第 1 步（当前立即执行）：先过「整页选页准确率门控（`page_size=1` 模拟）」，再改底层分配器
不要一上来就铺开全套跑分或先改 `CacheManager` 分配器，严格按两级门控稳扎稳打：

1. **门控 1A（选页算法生死门，在 4090 纯空卡 GPU `2 / 3 / 6 / 7` 上验证，绝对避开有 `postgres` 的 GPU 1）**：
   - 保持现有稳定运行的 `page_size=1` 引擎不动，只强制选择器**以完整的 16-token 对齐页块为原子保留/淘汰单元**（同时统计真实 `token_bimodal_stageq` 在 16-token 页划分下的真实页钉死膨胀率）。
   - 先用最长题 `multi_turn_long_context_129`（峰值 `40,791` vs 4090 KV 池 `42,506`，余量约 1,700）单题冒烟，记录峰值、截断与 0 OOM 确认无误后，再跑完整 `Blind-100`（`budget=5120, c=1`）：
     - **已有细粒度参照（4090 同口径已跑完）**：原完整方案 `31/100`、`turn+epcap` `30/100`、`agentkv` `23/100`、`token` `19/100`；
     - **简单整页排序基线（`page16_flat_stageq-5120`）**：相同 `StageQ-max` token 分数，按 16-token 整页聚合（页内 `top-4 mean` 防 `mean` 稀释）后全局直接选页；
     - **两级整页方案（`page16_span_stageq-5120`）**：`StageQ-max` + Turn 跨度首轮整页配额上限 + 跨度内按 16-token 整页择优（彻底消除段内打孔）；
     - **可选对照（`page16_flat_obs-5120`）**：无 `StageQ-max` 的普通整页排序，用于剥离 `StageQ-max` 在整页约束下的净贡献。
   - **决策线**：逐题对账谁赢谁输及相对原细粒度方案掉了哪些题。若相同页预算下 `Span-to-Page` 能保住高准确率且明显胜过简单整页选择，则立刻进入门控 1B；若两者打平或大幅掉分，优先在低成本的 `page_size=1` 下改进选页打分，不盲目改分配器。

2. **门控 1B（门控 1A 过关后，打通真 `--page-size 16` 物理页零拷贝回收与最小闭环验收）**：
   - 修改 [step3b_minisgl_bench.py](step3b_minisgl_bench.py#L219) 与 [manager.py](external/agentkv/engine/python/minisgl/eviction/manager.py#L55-L199) 支持 `--page-size 16` 零拷贝整页释放（同时关闭非 47D 模式的 `hidden_tap`）。
   - **最小工程验收单测**：会话 A 写入多页 → 触发驱逐释放中间整页 → 会话 B 申请并覆写被释放的物理页 → 会话 A 继续续写；逐项核对保留内容、RoPE 逻辑位置、`CacheManager.check_integrity()` 空闲页数及 `0` 字节 KV 搬运。

### 第 2 步（门控 1B 过关后）：补齐方向一 CCF-A 全套主表
1. 在 4090 上封死 `BFCL-200`（补齐 `Orig-100` 同口径对照 + 4090 `TP=2` 同口径 `Full KV` / YaRN）；
2. 跑通 **`page_size=16` 高并发压测（`B_max`、峰值物理页、吞吐、P95）**（如 5090 空出卡则顺手在 5090 补测第二代 GPU 对照）+ Table 2B 对齐吞吐 + `Per-Head AgentKV + StageQ-max` 对称消融；
3. 接入 **`tau2-bench` / `tau-bench`**（`airline` + `retail`）并补 1 个非 `<think>` 基座模型（如 `Llama-3.1-8B-Instruct` 或 `Qwen3-14B/32B`）。

### 第 3 步（方向一收尾后或间隙并行）：启动方向二试金石
1. 离线跑 **B2（长程注意力相变与 $\Delta\text{AUC}$ 诊断）** + 将 **B1（`AppWorld` 20~60 步长程任务）** 直连 Mini-SGLang 对比 `47D` vs `Turn`。
2. 依据实测结果独立推进第二篇「跨架构原生语义边界探针 × 长程 Agent 上下文/记忆管理」工作。
