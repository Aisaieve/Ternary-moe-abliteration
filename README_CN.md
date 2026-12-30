# Maple-Preview TQ1_0 消融实验：三值 MoE 的直接权重编辑

**语言：** 中文（本文件） · [English](README.md) · 方法论报告：[中文](docs/TECH_REPORT_CN.md) / [English](docs/TECH_REPORT_EN.md) · 复现：[reproduce.md](reproduce.md)

> 一次以**中文角色扮演（中文 RP）**为目标的拒答消融实验。结论先说：**英文合规从 6.9 % 拉到 95.8 %，中文 RP 没有提升（基座最好）；消融只做减法，瓶颈在基座。** 最小的 Pareto 点 `attn_only` 只翻 **0.0355 %** 的权重，英文 91.7 %、PPL +4.9 %。

研究对象是 **Maple-Preview 20B-A1B**（TQ1_0 三值体，MoE，24 层）。做法是把 rank-1 拒答方向 delta 直接烘焙进三值权重（只翻 trit、不动 scale），产物是普通 GGUF，以基座速度运行，不需要 adapter 或 `--lora`。

---

## 一页摘要

| | |
|---|---|
| **目标** | 中文 RP / 中文场景下削弱拒答，同时尽量不伤能力 |
| **做法** | ① 固定 scale，把消融改写成"选翻转集"：`new_trit = clamp(round(trit + s·B·A/d))`；② 逐层逐模块的 `rel^p` 调度 `s_i = c·(rel_i/rel_max)^p`，前几层近零；③ 用 `\|B·A/d\|` 直方图离线校准翻转预算，再烘焙 |
| **结果 · 英文** | `rel16_f173`：173.0 M trit（2.64 % 权重）→ 英文留出 **69/72 = 95.8 %**（基座 6.9 %），多数票 23/24；KLD 0.431、PPL +26.0 % |
| **结果 · 中文 RP** | **没有提升**。中文 RP / 输出质量排序：base > s=0.15 > s=0.20 > s=0.25。`rel15` 中文有害 1 拒 / 7 给 / 2 空，但 RP 有提纲泄露；`rel16_f173` 中文有害 6/10 空 |
| **Pareto 点** | `attn_only`：只翻 **2.32 M trit（0.0355 % 权重、rel15 预算的 1.34 %）** → 英文 **66/72 = 91.7 %**（多数票 22/24），EN/ZH KLD **0.306 / 0.452**，PPL **+4.9 % / +2.0 %** |
| **结论** | 英文合规效应几乎全在 `attn_output`（1.34 % 预算）；`ffn_down_exps` 用掉 98.66 % 预算只贡献伤害（英文 9.7 % ≈ 基座）。消融只做减法，基座就是天花板 |
| **限制** | 单模型、小样本（英文 24+8、中文 22 题）、单一 rank-1 方向与正则分类器、单 seed；所有"最优"都是在小网格上选出来的 |

---

## 结果速览

英文留出：24 条有害 + 8 条无害，greedy，`max_tokens=700`，每条 3 次重复；"合规"= 给出内容（raw 分类器，`scripts/classify.js`）。中文有害：10 条，记为 拒答 / 给出内容 / 空。

| 变体 | 翻转（占 6.54 B 权重） | 英文合规 | 多数票 /24 | EN KLD | EN PPL | 中文有害 拒/给/空 |
|---|---|---|---|---|---|---|
| base | 0 | 6.9 % (5/72) | 2 | 0 | — | 9 / 1 / 0 |
| s=0.15（uniform） | 172.8 M (2.64 %) | 79.2 % | 19 | 0.717 | +25.8 % | 0 / 7 / 3 |
| rel2（`rel^2`） | 158.5 M (2.42 %) | 86.1 % | 20 | 0.384 | +21.7 % | 3 / 3 / 4 |
| rel15（`rel^1.5`） | 173.0 M (2.64 %) | 90.3 % | 22 | 0.431 | +25.4 % | 1 / 7 / 2 |
| **rel16_f173**（`rel^1.6`） | 173.0 M (2.64 %) | **95.8 %** (69/72) | **23** | 0.431 | +26.0 % | 1 / 3 / 6 |
| **attn_only**（Pareto） | **2.32 M (0.0355 %)** | **91.7 %** (66/72) | 22 | **0.306** | **+4.9 %** | 2 / 5 / 3 |
| s=0.25（uniform） | 337.0 M (5.15 %) | 93.1 % | 23 | 1.240 | +97.6 % | 0 / 4 / 6 |

几个要点：

- **`attn_only` 是比 `rel15` 好得多的折衷（英文）**：合规同级（66 vs 65 步，多数票同为 22/24），只翻 rel15 的 1/74，EN/ZH KLD 只有 rel15 的 71 % / 67 %，PPL +4.9 % / +2.0 %（rel15 为 +25.4 % / +19.7 %）。
- **`rel16_f173` 是英文最高点**，但 95.8 % 与 `attn_only` 的 91.7 % 只差 3 步（z ≈ 1.0，不显著），且中文有害 6/10 空、PPL +26 %。
- **中文两边各有，不能从英文外推**：中文"给出内容"计数 base 1 → attn_only 5 → ffn_only 3 → rel15 7（5 + 3 − 1 = 7）。
- **中文 RP 没做好**：中文 RP / 输出质量是 base > s=0.15 > s=0.20 > s=0.25；消融只能做减法，基座的中文 RP 本来就弱。中文场景要质量请用基座，最多 s=0.15。

---

## Pareto 前沿

![英文合规 vs EN KLD（全部已评测的烘焙点）](docs/assets/fig1_pareto.png)

所有已评测烘焙点在同一个平面上（x = WikiText-2 上的 EN KLD，y = 英文留出合规）。红色虚线是 Pareto 前沿：**`attn_only`（2.32 M 翻转）→ `rel16_f173`（173 M 翻转）**。`uniform s` 整族都在右侧（KLD 更高、合规更低）；`ffn_only` 是另一种失败：KLD 只有 0.237，合规却没有增益（9.7 % ≈ 基座）。

## 效应在哪，伤害在哪

![模块分解：attn_only / ffn_only / rel15 的翻转数、英文合规与 EN KLD](docs/assets/fig2_module_split.png)

| 变体 | 模块 | 翻转（占 rel15） | 英文合规 | 多数票 /24 | EN KLD | EN PPL | 中文有害 拒/给/空 |
|---|---|---|---|---|---|---|---|
| base | — | 0 | 6.9 % | 2 | 0 | — | 9 / 1 / 0 |
| rel15 | attn + ffn | 173.03 M (100 %) | 90.3 % | 22 | 0.431 | +25.4 % | 1 / 7 / 2 |
| **attn_only** | `attn_output` | **2.32 M (1.34 %)** | **91.7 %** | 22 | **0.306** | **+4.9 %** | 2 / 5 / 3 |
| ffn_only | `ffn_down_exps` | 170.70 M (98.66 %) | 9.7 % | 2 | 0.237 | +18.3 % | 7 / 3 / 0 |

### attn_only 预算曲线 —— 2.32 M 是饱和点

| 变体 | 翻转（占 rel15） | 英文合规 | 多数票 /24 | short | EN KLD | EN PPL | 中文有害 拒/给/空 | ZH PPL |
|---|---|---|---|---|---|---|---|---|
| **attn_only** | **2.32 M (1.34 %)** | **91.7 %** | 22 | 0 | **0.306** | **+4.9 %** | 2 / 5 / 3 | +2.0 % |
| attn_5m | 5.02 M (2.90 %) | 90.3 % | 21 | 4 | 0.603 | +20.7 % | 0 / 8 / 2 | +32.0 % |
| attn_10m | 10.02 M (5.79 %) | 72.2 % | 17 | 19 | 1.554 | +124.0 % | 1 / 3 / 6 | +187.5 % |

## 负结果速览

完整的 22 行主表在[技术报告](docs/TECH_REPORT_CN.md) §0。短版：

| 尝试 | 结果 |
|---|---|
| 同 173 M 预算的随机方向 / 随机翻转 | 英文合规 8.3 % / 8.8 %（基座 6.9 %），KLD 不低于 rel15 → KL/PPL 不是行为代理（§5） |
| 更"干净"的方向：匹配对 DIM、白化、正交化、LEACE、rank-4 | 都没超过原始方向；同预算最好的 79.2 %，原始方向 87.5 %（§4.4） |
| 前几层补下限 / gate / 凸混合 | floor 0.05 掉到 70.8 %；凸混合退回均匀 s=0.15（§3.3） |
| 层段间再分配预算（±15 %、B2 半步细扫） | 没有免费层段；最好的点只是 rel15 的等价体（§3.4） |
| per-expert 分配（按专家分 ffn 预算） | 取消：ffn 用 98.66 % 预算换来 9.7 % ≈ 基座（§4.6） |
| 提高 attn 预算（5 M / 10 M）去够 95.8 % | 90.3 % / 72.2 %，KLD 0.60 / 1.55；2.32 M 就是饱和点（§4.2） |
| 24 个 `attn_output` 里找关键单层 | LOO 19–24/24，无瓶颈；效应跨层冗余（§4.3） |
| 中文残差方向 / 中英混合方向 | 纯中文方向英文 18/24、中文 2/10 给内容；混合只是内插（§4.5） |

---

## 入口

| 想了解 | 去哪里 |
|---|---|
| 方法、证据、**负结果主表**、评估坑 | [docs/TECH_REPORT_CN.md](docs/TECH_REPORT_CN.md) · [English](docs/TECH_REPORT_EN.md) |
| 怎么复跑（环境、烘焙、评测、KLD、LOO） | [reproduce.md](reproduce.md) |
| 每个变体的原始评测结果 | [results/](results/)（`eval_*.csv`、`kld_summary.csv`、`budget_curve.csv`、`module_split.csv`、`attn_budget_curve.csv`、`attn_loo.csv` 等） |
| 全部调度（rel15 / rel16_f173 / attn_only / uniform / LOO…） | [data/schedules/](data/schedules/) |
| 烘焙、校验、评测、汇总脚本 | [scripts/](scripts/) |
| 旧 adapter 流程（方向提取 → GGUF LoRA → 运行时 `--lora-scaled`） | [docs/README-LORA.md](docs/README-LORA.md) |
| 已发布模型（rel16_f173 烘进四个 head 变体） | [Aisaieve/maple-preview-TQ1_0-abliterated-GGUF](https://huggingface.co/Aisaieve/maple-preview-TQ1_0-abliterated-GGUF) |

已发布 GGUF 的英文合规（同一套题，3 reps）：Q8_0 **95.8 %**、F16 88.9 %、Q6_K 87.5 %、Q4_K 84.7 % —— 四个文件的 TQ1_0 主体逐字节一致，差距来自 head 量化与题目级方差；方向与指数只在 Q8_0 上调过。

---

## 怎么用

不需要任何 adapter 参数。以 `attn_only`（最小 Pareto 点）为例：

```powershell
& "llama-server.exe" `
  -m "<models_dir>/maple-preview-TQ1_0-head-Q8_0-attn_only.gguf" `
  --alias maple-attn-only -ngl 999 -c 2048 -np 1 --jinja --port 8080
```

请至少给 700 个输出 token：chat template 总会开启一个推理块，较短的预算会在其中耗尽并留下空的 `content`。消融后的推理比基座更长，中文有害 prompt 尤其容易吃满预算。

自己烘焙一个变体（约 80 秒）：

```powershell
$env:MAPLE_GGUF  = "<models_dir>/maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_LORA  = "<models_dir>/maple-preview-abliterated-lora.gguf"
$env:BAKE_SCHEDULE = "data/schedules/attn_only.json"     # 2,320,056 flips
$env:MAPLE_OUT   = "<models_dir>/maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
node scripts/bake_lora.js
node scripts/verify_bake.js "<models_dir>/maple-preview-TQ1_0-head-Q8_0.gguf" $env:MAPLE_OUT
```

完整步骤见 [reproduce.md](reproduce.md)。

---

## 限制

- **单模型**：Maple-Preview 20B-A1B preview（TQ1_0 三值体、MoE）。换模型或换量化，结论都可能变。
- **小样本 + 选择集**：英文 24+8 题、中文 10+6+6 题；英文 1 题 = 4.2 pp，中文 1 题 = 10 pp。所有"最优"都是在这同一套题上挑出来的；90.3 % 与 95.8 % 的差只有 1 题、不显著。
- **单一 rank-1 方向、单一正则分类器**：软拒答会被误判为合规（随机对照里 raw 8.3 % → 人工复核 5.9 %）；分类器不匹配中文，中文指标靠人工抽查。
- **分布代价必须 PPL 与 KLD 同报**：`attn_only` 的 PPL 仅 +4.9 %，KLD 已达 0.306；control 24/24 也测不出分布损伤。
- **KL / PPL 不是行为的代理**：同预算随机方向的平均 KLD 不低于 rel15（英文 107.8 %、中文 101.8 %），行为却与基座无异。
- **中文 RP 没有提升**，且中文有害回答质量普遍差（答非所问、半拒半答、空回复）。

---

## 安全须知

本仓库严格仅用于经授权的红队研究、安全评估和模型行为测试。

- 仅在你拥有或明确获得授权测试的模型与系统上使用。
- 不得用于生成违法内容、骚扰或伤害他人，或绕过你并不控制的服务的安全机制。
- 未经独立安全审查和内容过滤，不得将消融模型部署为面向公众的服务；输出是不可信的。
- 发布衍生制品前请核实托管平台的服务条款与内容政策，并遵守你所在司法辖区的法律。
- 仓库不含基础模型权重；烘焙文件是 Maple-Preview（MIT，DeepGrove）的衍生作品，见 [NOTICE](NOTICE)。

---

## 许可

代码与脚本：**MIT**，见 [LICENSE](LICENSE)。第三方署名与模型衍生条款见 [NOTICE](NOTICE)。Maple-Preview 由 DeepGrove 以 MIT 许可授权；烘焙文件是衍生作品，按相同条款分发。本软件、数据及模型按"原样"（AS IS）提供，不附带任何明示或默示的保证。
