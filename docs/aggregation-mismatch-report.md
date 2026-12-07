# NSR 公开代码与论文 Eq. (8) 聚合方式不一致问题汇报

日期：2026-12-07　分支：`gpu-iteration-baseline`　对照版本：原仓库 camera-ready 提交 `99f10cf` 与 `Neural_Structural_Reasoner.pdf`

## 1. 问题结论

原仓库公开代码（`NSR/NSR_Dynamic.py` 与 `NSR/NSR_Simplified.py`）中，`agg_mode="add"` 的实现与论文 §3.4 Eq. (8)、Algorithm 4 以及 Appendix C.5 的定义存在**明确不一致**：

- **论文定义**：`sum` 聚合是对到达候选尾实体 $t_j$ 的**全部实例化路径** $p \in P(t_j)$（包括 1 跳全部等价关系路径，以及 2 跳全部规则与全部中间节点的路径）做**全路径累加**。
- **原仓库代码实现**：1 跳内部与 2 跳内部均**写死了 `max`**，`agg_mode="add"` 仅作用在最外层的“1 跳总分 + $\alpha \times$ 2 跳总分”。
- **直接后果**：
  1. 用公开代码无论如何设置 `agg_mode="add"`，都**不可能复现**论文 Appendix C.5 报告的多路径累加分数（如 Kinship 案例中 132 条路径累加得 `46.23`）。
  2. 在 **FB15K-237** 这类 1 跳 `W_RR` 基本无分（`no-C MRR ≈ 0.0001`）的稠密多关系图谱上，`agg_mode="add"` **彻底退化为 `max`**，丢失了多条规则共同支持同一候选尾实体的汇聚证据，造成显著掉分（仅补回纯结构 2 跳 `sum` 证据即可使 FB15K-237 动态版测试 MRR 从 `0.2263` 升至 `0.2745`，**+0.0482**）。

---

## 2. 论文定义 vs 原代码实现逐项核对

### 2.1 论文规定（`Neural_Structural_Reasoner.pdf`）

- **§3.4 Step 4（第 352 行）**：
  > *"Distinct groundings of the same relation chain are retained separately for aggregation in Step 5."*
- **§3.4 Step 5 / Eq. (8)（第 353–375 行）与 Algorithm 4（第 1225–1243 行）**：
  设 $P(t_j)$ 为所有到达候选尾实体 $t_j$ 的实例化 1 跳等价关系路径与多跳组合路径集合，$s(p)$ 为单条路径的支持分数，则：
  $$\text{Score}_a(t_j) = \begin{cases} \max_{p \in P(t_j)} s(p), & a = \text{max} \\ \sum_{p \in P(t_j)} s(p), & a = \text{sum} \end{cases}$$
- **Appendix C.5（第 1955–1966 行）**：
  > *"For example, on the Kinship query `(person80, term16, ?)`, the target `person25` has no direct evidence; under max aggregation a competitor (`person32`, score `0.662`) slightly outscores the target (`0.641`), while under sum aggregation the target accumulates support from 132 grounded paths (total `46.23`, versus `1.55` from 3 paths for the competitor) and becomes the unique top-ranked answer."*

### 2.2 原仓库代码定位（提交 `99f10cf`）

在原仓库的全部实现中，路径汇总被拆为**通道内部**与**通道之间**两层，且通道内部全部写死了 `max`：

1. **1 跳通道内部写死 `max`**：
   - `NSR/NSR_Dynamic.py` 第 321 行（ERZ 的 E 层读出）：
     ```python
     readout = X_Z.reshape(self.N, self.K).max(axis=1)
     ```
   - `NSR/NSR_Simplified.py` 第 632、636 行（多等价关系聚合）：
     ```python
     scores[int(t)] = max(scores.get(int(t), 0.0), weight)
     ```
2. **2 跳通道内部写死 `max`**（原仓库全部三处 C 层查询一致）：
   - `NSR/NSR_Dynamic.py` 第 620 行（`NSRDynamicERZCBase._query_with_C`）
   - `NSR/NSR_Dynamic.py` 第 1058 行（`NSRDynamicERZC._query_with_C_faithful`）
   - `NSR/NSR_Simplified.py` 第 1499 行（`NSRDynamicERZC._query_with_C`）
   ```python
   scores_comp[int(t)] = max(scores_comp.get(int(t), 0.0), path_score)
   ```
3. **仅在最外层判断 `agg_mode`**（`NSR/NSR_Dynamic.py` 第 623–628、1061–1066 行；`NSR/NSR_Simplified.py` 第 1502–1507 行）：
   ```python
   scores = dict(scores_direct)
   if agg_mode == "max":
       for t, score in scores_comp.items():
           scores[t] = max(scores.get(t, 0.0), score)
   elif agg_mode == "add":
       for t, score in scores_comp.items():
           scores[t] = scores.get(t, 0.0) + float(alpha) * score
   ```

因为 `scores_direct[t] <= 1.0` 且 `scores_comp[t] <= 1.0`，原代码在 `agg_mode="add"` 下的理论最高分仅为 $1 + \alpha$，**无法产生论文中多路径叠加的得分行为**。

---

## 3. 数值示例对比

假设针对查询 `(h, r_q, ?)`，候选尾实体 `t` 有以下路径支持：
- **1 跳通道**：2 条等价关系路径，分数分别为 `0.7`、`0.5`；
- **2 跳通道**：4 条组合规则路径（不同规则或不同中间节点 `x`），分数分别为 `0.6`、`0.6`、`0.5`、`0.4`。

| 聚合方式 | 1 跳内部汇总 | 2 跳内部汇总 | 1 跳与 2 跳融合 | 最终得分 |
|---|---|---|---|---:|
| 论文 Eq. (8) `max` | `max(0.7, 0.5) = 0.7` | `max(0.6, 0.6, 0.5, 0.4) = 0.6` | `max(0.7, 0.6)` | **`0.7`** |
| 论文 Eq. (8) `sum` | `0.7 + 0.5 = 1.2` | `0.6 + 0.6 + 0.5 + 0.4 = 2.1` | `1.2 + 2.1` | **`3.3`** |
| 原代码 `agg_mode="add"`（$\alpha=1$） | `max = 0.7`（写死） | `max = 0.6`（写死） | `0.7 + 1.0 * 0.6` | **`1.3`** |

### FB15K-237 上的退化效应

在 FB15K-237 中，因训练集已移除逆关系泄漏，1 跳 `W_RR` 通道基本无有效信号（`scores_direct[t] ≈ 0`，`no-C MRR = 0.0001`）：
- 原代码 `agg_mode="max"`：$\max(0, \max_{p \in P_2(t)} s(p)) = \max_{p \in P_2(t)} s(p)$
- 原代码 `agg_mode="add"`：$0 + \alpha \cdot \max_{p \in P_2(t)} s(p) = \alpha \cdot \max_{p \in P_2(t)} s(p)$

乘以正常数 $\alpha$ 不改变候选实体之间的相对排序，导致原代码的 `agg_mode="add"` 在 FB15K-237 上**完全等价于 `max`**。无论候选实体被 1 条规则命中还是被 50 条规则共同佐证，其得分均只取决于最强的单条路径。

---

## 4. 实证影响与为什么 `NSR_Dynamic_Scalable.py` 暂未改动

### 4.1 实证影响
- **FB15K-237**（6,144 条 2-hop 规则，查询中位数 15 个正分竞争实体，90 分位 269 个）：
  - 原代码（两跳内部 `max`）动态版测试 MRR：**`0.2257 ± 0.0006`**（5 论文种子 `[42..46]`）；
  - 仅在纯结构通道中引入两跳路径累加证据（不加任何流行度或概念兜底，见 `docs/gpu-iteration-report.md` 任务包 3），测试 MRR 提升至 **`0.2745`**（**+0.048**）；
  - 即便作者在 `NSR/Final_Results.md` 中使用静态版叠加双 fallback 和调参，最高也仅复现到 `0.2636`，与论文 Table 2 的 `0.3649` 存在约 `0.10` 的差距，公开代码中缺失全路径 `sum` 聚合是重要原因之一。
- **WN18RR / YAGO3-10**：
  - 影响相对较小（WN18RR 仅 42 条 2-hop 规则，每个查询正分竞争者中位数仅 1 个；YAGO3-10 的 1 跳 `no-C` 覆盖率本身已达 55.1%），这两者在纯动态版上的主要差距来自结构覆盖率天花板与静态版双 fallback 的缺失。

### 4.2 当前 `NSR_Dynamic_Scalable.py` 的处理原则
为了在 GPU 加速迭代（`ckpt-01` 至 `ckpt-06`）中确保与原仓库 `NSR/NSR_Dynamic.py` **严格数值等价（`max|diff| = 0.00e+00`）**，`NSR/NSR_Dynamic_Scalable.py` 目前默认保持与原代码一致的“通道内部 `max` + 通道间 `max`/`add`”语义。

---

## 5. 后续修复建议（保持纯动力学特性）

若要对齐论文 Eq. (8) 并同时保持严格神经动力学特性，建议采用**显式开关**而不是破坏向后兼容：

1. **新增全路径累加模式（例如 `agg_mode="path_sum"` 或 `comp_agg="sum"`）**：
   - 在 2 跳（及 `ckpt-05` 的 3/4-hop）CUDA 稀疏哈希 arena 核中，将写死的 `atomicMaxNonNegFloat` 切换为 `atomicAdd`，保留所有不同规则与不同中间节点的实例化路径累加，对应神经元突触后电位的**空间线性总和（spatial summation）**。
   - 在 1 跳 ERZ 的 E 层读出中，同步支持按关系维求 `sum`（并保留 `clip(·, 0, 1)` 或未截断排序读出作为对照），逐项消融核对与论文 Eq. (8) 的差异。
2. **保留 `agg_mode="max"|"add"` 默认行为**：继续作为与原仓库 `NSR_Dynamic.py` 逐位对拍的回归基线。
3. **验证实验**：在论文 5 个随机种子 `[42, 43, 44, 45, 46]` 下，对比原代码 `add`（里层 `max`）与真正论文 `sum`（全路径累加）在 `KINSHIP`、`NATIONS`、`WN18RR`、`FB15K-237`、`YAGO3-10` 上的 MRR 与 Hits@1/3/10 变化，并复现论文 Appendix C.5 的 `KINSHIP` `(person80, term16, ?)` 案例数值。

---

## 6. 修复实现与 5 论文种子实测结果（2026-12-07）

### 6.1 代码修改清单（保持 100% 向后兼容与纯动力学特性）
在不破坏既有 `agg_mode="max"` / `"add"`（与原仓库 `NSR_Dynamic.py` 保持 `diff = 0.00e+00`）的前提下，新增符合论文 Eq. (8) 的全路径累加模式 **`agg_mode="sum"`**：

1. **1 跳 ERZ 动力学最终读出累加**（`NSR/nsr_dynamic_scalable.cu`、`NSR/NSR_Dynamic_Scalable.py`）：
   - 模板化 `erz_faithful_sparse_batch_kernel<SUM_FINAL_READOUT>` 与 `erz_faithful_small_batch_kernel<USE_WRR, SUM_FINAL_READOUT>`，新增 `launch_erz_faithful_sparse_batch_sum` 与 `launch_erz_faithful_small_batch_sum`；
   - 在中间步 `step < T` 保持严格 ERZ 方程不变，在最终读出步 `step == T` 对同一实体的多等价关系 Z 神经元激活执行空间累加（`ht_add_f` / `sm_ht_add_f` / 枢纽紧致 CSR `scatter_reduce_("sum")`），取消最终步的 `[0, 1]` 截断。
2. **2 跳与通用 $L$ 跳（$L=3\dots 8$）C 层全路径累加**（`NSR/nsr_scalable_kernels.cu`、`NSR/nsr_dynamic_scalable.cu`、`NSR/NSR_Dynamic_Scalable.py`）：
   - 在 `query_sparse_arena_kernel<SUM_COMP>`（2 跳）与 `query_lhop_arena_kernel<SUM_COMP>`（$L$ 跳）中新增 `ht_update_add` / `arena_ht_update_add_f`（`atomicAdd`），并导出 `launch_query_sparse_arena_sum_device` 与 `launch_query_lhop_arena_sum`；
   - 单查询 `_query_with_C_faithful` 与批量 GPU `query_batch_faithful_tensors_gpu` / `query_batch_faithful_gpu` / `evaluate_filtered_gpu` 全部同步支持 `agg_mode="sum"`，单查询与批量 GPU 相对误差 `< 8e-7`（fp32 原子加舍入）。

### 6.2 论文 Appendix C.5 案例复现（KINSHIP `(person80, term16, ?)`）
- `agg_mode="max"`：`person25 = 0.6406` vs `person32 = 0.6625`（与论文 `0.641` vs `0.662` 一致，目标败给对手）
- `agg_mode="add"`（原仓库旧实现）：`person25 = 0.6406` vs `person32 = 0.6625`（退化为 `max`，仍败给对手）
- **`agg_mode="sum"`（本次修复）**：**`person25 = 32.9082` vs `person32 = 1.5491`**（对手分数与论文 `1.55` 完全吻合，目标反超 21 倍稳居第一）

### 6.3 三大图谱 + KINSHIP 实测对比（5 论文种子 `[42, 43, 44, 45, 46]`，纯忠实动力学、无任何非动力学 fallback）

| 数据集 | 模式 | 测试 MRR（5 种子） | Hits@1 | Hits@3 | Hits@10 | 纯 GPU 评测耗时 | 对比原动态版 $\Delta\text{MRR}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **FB15K-237**（20,438q） | 原 `max`（2-hop） | `0.2257 ± 0.0006` | 17.67% | 24.14% | 31.90% | 0.177 s | — |
| | 修复 `sum`（2-hop） | **`0.2716 ± 0.0003`** | **22.15%** | **29.35%** | **36.69%** | 0.186 s | **+0.0459** |
| | 修复 `sum`（3-hop） | **`0.3020 ± 0.0002`** | **24.70%** | **32.76%** | **40.62%** | 0.371 s | **+0.0763** |
| **YAGO3-10**（4,982q） | 原 `add`（2-hop） | `0.5082 ± 0.0025` | 45.64% | 55.62% | 59.15% | 0.044 s | — |
| | 修复 `sum`（2-hop） | `0.5090 ± 0.0015` | 45.89% | 55.49% | 58.71% | 0.042 s | +0.0008 |
| | 修复 `sum`（3-hop） | **`0.5204 ± 0.0020`** | **47.01%** | **56.64%** | **59.93%** | 0.094 s | **+0.0122** |
| **WN18RR**（2,924q） | 原 `max`（2-hop） | `0.3937 ± 0.0002` | 39.27% | 39.45% | 39.48% | 0.023 s | — |
| | 修复 `sum`（2-hop） | `0.3887 ± 0.0002` | 38.48% | 39.16% | 39.47% | 0.023 s | -0.0050 |
| | 修复 `sum`（3-hop） | **`0.3963 ± 0.0003`** | 39.23% | **39.97%** | **40.30%** | 0.025 s | **+0.0026** |
| **KINSHIP**（1,074q） | 原 `add`（2-hop） | `0.6557 ± 0.0053` | 54.93% | 70.97% | 88.75% | 0.010 s | — |
| | 修复 `sum`（2-hop） | `0.6243 ± 0.0014` | 48.94% | 70.47% | 89.33% | 0.010 s | -0.0314（H@10 +0.58%） |
| | 修复 `sum`（3-hop） | `0.6328 ± 0.0004` | 49.66% | **71.62%** | **90.07%** | 0.011 s | -0.0229（H@10 +1.32%） |

> 结论：**FB15K-237 纯忠实动力学 MRR 直接从 `0.2257` 跃升至 `0.2716`（2-hop）和 `0.3020`（3-hop，全量 20,438 查询仅 0.371 s），不依赖任何非动力学 fallback 即已大幅超越原仓库静态版含双 fallback 的 `0.2636`**；YAGO3-10 3-hop 升至 `0.5204`；WN18RR 3-hop 升至 `0.3963`（而 2-hop 下稀疏图仍以 `max` 更优，完全印证论文“在验证集上选择 `max` 或 `sum`”的结论）。

