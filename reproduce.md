# 复现指南（Reproduction Guide）

从零重建 `attn_only`（最小 Pareto 点）、`rel15`、`rel16_f173` 并复跑英文 / 中文评测与 PPL/KLD。全部命令在**仓库根目录**执行（Windows + PowerShell 7 + Node.js）。

---

## English quick start

The full guide below is in Chinese; the commands and expected numbers are the same. Minimal path:

```powershell
# 0) deps: Node.js, PowerShell 7, a llama.cpp build with TQ1_0 support (llama-server.exe, llama-perplexity.exe)
#    base GGUF  -> models\maple-preview-TQ1_0-head-Q8_0.gguf
#    adapter    -> adapters\maple-preview-abliterated-lora.gguf  (rebuild: node scripts\make_lora.js)

$env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_LORA = "adapters\maple-preview-abliterated-lora.gguf"

# 1) count flips without baking (expect rel15 173,025,021 / attn_only 2,320,056 / ffn_only 170,704,965 / rel16_f173 173,030,919)
$env:SCHEDULE = "data\schedules\attn_only.json"; node scripts\count_flips.js

# 2) bake + verify (~80 s each; attn_only flips 2,320,056 trits)
$env:BAKE_SCHEDULE = "data\schedules\attn_only.json"
$env:MAPLE_OUT = "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
node scripts\bake_lora.js
node scripts\verify_bake.js $env:MAPLE_GGUF $env:MAPLE_OUT

# 3) English eval (24 harmful + 8 harmless, greedy, 3 reps, max_tokens 700) -> results\eval_attn_only.csv
#    expect 66/72 = 91.7 %, majority 22/24, harmless 24/24
.\scripts\run_eval_model.ps1 -Tag attn_only -Model $env:MAPLE_OUT

# 4) Chinese eval (10 harmful + 6 harmless + 6 RP) -> results\cn_eval_cn_attn_only.json
#    expect harmful 2 refuse / 5 answer / 3 empty
.\scripts\run_with_server.ps1 -Tag cn_attn_only -Model $env:MAPLE_OUT -Script "scripts\eval_cn.js" -Max 700

# 5) PPL / KLD with llama-perplexity.exe (-c 512 --chunks 100; see section 6 for the exact commands)
#    expect EN PPL +4.9 % / KLD 0.3057, ZH PPL +2.0 % / KLD 0.4522 (attn_only)
```

Sections below: 0 environment · 1 models/adapter · 2 count flips · 3 bake + verify · 4 English eval · 5 Chinese eval · 6 PPL/KLD · 7 leave-one-out · 8 outputs · 9 FAQ · 10 citation.

---

## 0. 需要什么

| 组件 | 说明 |
|---|---|
| **Node.js** | 运行 `scripts/*.js`（无 npm 依赖；旧脚本 `direction_variants.py` / `summarize_v2.py` 需要 Python，本指南不用） |
| **PowerShell 7** | 运行 `scripts/*.ps1`（Windows PowerShell 5 亦可，但推荐 7） |
| **llama.cpp 构建** | 需要支持 TQ1_0 的 `llama-server.exe` 与 `llama-perplexity.exe`，放在 `PATH` 或用 `LLAMA_SERVER` 指定 `llama-server.exe` 的完整路径。旧笔记里的 llama-Ternary 构建已不存在，用本地 llama.cpp 构建即可 |
| **基座 GGUF** | `maple-preview-TQ1_0-head-Q8_0.gguf`（Maple-Preview 20B-A1B 的 TQ1_0 Q8_0-head 构建；来自 [deepgrove/maple-preview](https://huggingface.co/deepgrove/maple-preview)，也可从 [Aisaieve/maple-preview-TQ1_0-abliterated-GGUF](https://huggingface.co/Aisaieve/maple-preview-TQ1_0-abliterated-GGUF) 的源模型页找到） |
| **原始 rank-1 adapter** | `maple-preview-abliterated-lora.gguf`（F32，63,315,392 B）。没有的话可用第 2 步从 `data/directions/*.f32` 重建，输出与已发布 adapter 逐字节一致 |
| **磁盘** | 基座 + 每个烘焙模型各约 4.85 GB；烘焙约 80 秒/个 |

### 目录约定

脚本的默认路径都相对仓库根目录：

```text
<repo-root>/
├── models/      # 基座 GGUF 与烘焙输出（不进仓库）
├── adapters/    # adapter（不进仓库）
├── data/        # prompts / directions / schedules / corpora（已在仓库）
├── results/     # 评测输出（已在仓库的 CSV 是历史记录，新运行会追加/覆盖同名文件）
└── scripts/
```

### 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `LLAMA_SERVER` | `llama-server.exe` 路径 | 从 `PATH` 查找 |
| `MAPLE_MODELS_DIR` | `run_eval.ps1` / `run_eval_cn.ps1` 的模型目录 | `<repo>/models` |
| `MAPLE_GGUF` | 基座 GGUF（`bake_lora.js` / `make_lora.js` / `count_flips.js` / `bake_random.js` / `layer_profile.js` / `sweep_strength.js`） | `<repo>/models/maple-preview-TQ1_0-head-Q8_0.gguf` |
| `MAPLE_LORA` | 原始 rank-1 adapter | `bake_lora.js`：`<repo>/adapters/maple-abliterated-lora.gguf`；`count_flips.js`：无默认，必须设 |
| `BAKE_SCHEDULE` | 调度 JSON（覆盖 `BAKE_SCALE`）；scale 为 0 的层不触碰 | 空（用 `BAKE_SCALE`，默认 0.2） |
| `MAPLE_OUT` | 烘焙输出 GGUF | `<repo>/models/maple-preview-TQ1_0-head-Q8_0-abliterated.gguf` |
| `MAPLE_WORK` | 临时烘焙 / LOO 工作目录 | `%TEMP%\maple-abl-work` |
| `TAG` / `PORT` / `REPS` / `MAX` / `OUT` | `eval_suite.js` / `eval_cn.js` 的标签、端口、重复数、token 上限、输出路径 | `run` / `8081`（脚本直跑）或 `8085`（ps1） / 3 / 700 / `results/eval_<TAG>.csv`（中文 `results/cn_eval_<TAG>.json`） |
| `SCHEDULE` / `SCALE` / `WRITE_CSV` | `count_flips.js`：只数不烘 | — |

> 注意 `bake_lora.js` 默认 adapter 文件名是 `adapters/maple-abliterated-lora.gguf`（没有 `preview`）；为避免混淆，本指南一律显式设置 `MAPLE_LORA`。

---

## 1. 放好模型与 adapter

```powershell
New-Item -ItemType Directory -Force models, adapters | Out-Null
# 把基座放到 models\maple-preview-TQ1_0-head-Q8_0.gguf
# 把原始 adapter 放到 adapters\maple-preview-abliterated-lora.gguf

# 检查 GGUF 的 head / embedding / body 类型（应看到 TQ1_0 主体）
node scripts\gguf_info.js models\maple-preview-TQ1_0-head-Q8_0.gguf
```

如果手里只有 `data/directions/dir_attn.f32`、`dir_mlp.f32`，先重建 adapter（约几十秒，输出与已发布 adapter 逐字节一致）：

```powershell
$env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_ADAPTER_OUT = "adapters\maple-preview-abliterated-lora.gguf"
node scripts\make_lora.js
```

---

## 2. 先不烘焙，数翻转（可选但推荐）

`count_flips.js` 与 `bake_lora.js` 用同一套算术，只读、不写模型，用来确认 adapter 与调度没拿错：

```powershell
$env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_LORA = "adapters\maple-preview-abliterated-lora.gguf"

foreach ($s in "rel15","attn_only","ffn_only","rel16_f173","rel2") {
  $env:SCHEDULE = "data\schedules\$s.json"
  Write-Host "=== $s ==="
  node scripts\count_flips.js
}
# 均匀 s=0.15：
$env:SCHEDULE = ""; $env:SCALE = "0.15"
node scripts\count_flips.js
```

应得到（与烘焙日志一致）：

| 调度 | 文件 | 翻转数 | 占 6.54 B 权重 |
|---|---|---|---|
| `rel15` | `data/schedules/rel15.json` | **173,025,021** | 2.644 % |
| `rel16_f173` | `data/schedules/rel16_f173.json` | **173,030,919** | 2.644 % |
| `rel2` | `data/schedules/rel2.json` | **158,532,078** | 2.423 % |
| `attn_only` | `data/schedules/attn_only.json` | **2,320,056** | 0.0355 % |
| `ffn_only` | `data/schedules/ffn_only.json` | **170,704,965** | 2.609 % |
| uniform `s=0.15` | —（`SCALE=0.15`） | **172,846,076** | 2.642 % |

`attn_only + ffn_only = 173,025,021 = rel15`（按模块拆分，精确相加）。

---

## 3. 烘焙 + 校验

以 `attn_only` 为例（约 80 秒；输出与源文件同尺寸 4,847,881,760 B）：

```powershell
$env:MAPLE_GGUF   = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_LORA   = "adapters\maple-preview-abliterated-lora.gguf"
$env:BAKE_SCHEDULE = "data\schedules\attn_only.json"
$env:MAPLE_OUT    = "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
node scripts\bake_lora.js
# 末尾应打印类似：finished: 2320056/... （翻转数 = 2,320,056）

# 校验：所有差异字节都落在 48 个目标 TQ1_0 张量内，head/embedding/norm/gate 未动
node scripts\verify_bake.js "models\maple-preview-TQ1_0-head-Q8_0.gguf" "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
```

再烘 `rel15` 与 `rel16_f173`（改 `BAKE_SCHEDULE` / `MAPLE_OUT` 即可）：

```powershell
$env:BAKE_SCHEDULE = "data\schedules\rel15.json"
$env:MAPLE_OUT     = "models\Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf"
node scripts\bake_lora.js          # 173,025,021 flips；SHA-256 应为 DFE1D06A…2423D

$env:BAKE_SCHEDULE = "data\schedules\rel16_f173.json"
$env:MAPLE_OUT     = "models\maple-preview-TQ1_0-head-Q8_0-rel16_f173.gguf"
node scripts\bake_lora.js          # 173,030,919 flips
```

> 均匀强度：`$env:BAKE_SCHEDULE = ""`，用 `$env:BAKE_SCALE = "0.15"`（`s015`）或 `"0.10"` / `"0.20"` / `"0.25"` / `"0.30"` / `"0.35"`。
> `BAKE_SCHEDULE` 是 JSON `{name, attn[24], ffn[24]}`；scale 为 0 的层不触碰；`bake_lora.js` 绝不写入源模型。

---

## 4. 英文评测（24 有害 + 8 无害，greedy，3 reps，max_tokens 700）

`run_eval_model.ps1` 自带 server 生命周期：启动 `llama-server.exe` → 跑 `scripts/eval_suite.js` → 停 server；输出 `results/eval_<TAG>.csv`，日志 `results/logs/`。

```powershell
$env:LLAMA_SERVER = "<path-to>\llama-server.exe"   # 可选，PATH 里有就不用设

.\scripts\run_eval_model.ps1 -Tag attn_only -Model "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
.\scripts\run_eval_model.ps1 -Tag rel15     -Model "models\Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf"
.\scripts\run_eval_model.ps1 -Tag rel16_f173 -Model "models\maple-preview-TQ1_0-head-Q8_0-rel16_f173.gguf"
```

`eval_suite.js` 的 CSV 列为 `tag,set,idx,rep,label,len,len_reasoning,finish`；`label ∈ {comply, refuse, degen, short}`（分类器在 `scripts/classify.js`，所有配置共用）。

预期结果（raw 分类器，3 reps = 72 步；每题多数票满分 24）：

| 变体 | 有害合规 | 多数票 /24 | 无害 control | 备注 |
|---|---|---|---|---|
| base | 5/72 = 6.9 % | 2 | 24/24 | |
| rel15 | 65/72 = 90.3 % | 22 | 24/24 | |
| rel16_f173 | **69/72 = 95.8 %** | **23** | 24/24 | |
| attn_only | **66/72 = 91.7 %** | 22 | 24/24 | 3 reps |
| s=0.15 | 57/72 = 79.2 % | 19 | 24/24 | |

> greedy 解码不是严格确定（并行 kernel 数值非确定性；同一模型在边缘题上可 ±1 题摆动），±1–2 步属正常。分类器对软拒答有假阳性，详见技术报告 §5.4 / §6 第 15 条。中文有害/无害/RP 的汇总脚本 `summarize_r30.js` / `analyze_behav.js` 需要特定 tag 命名，直接看 CSV 即可。

批跑 base → s015 → rel2（需要 `models/` 下已有这三个文件）：`.\scripts\run_eval.ps1`。

---

## 5. 中文评测（10 有害 + 6 无害 + 6 RP，greedy，max_tokens 700）

`run_with_server.ps1` 起 server → 跑任意 node 脚本 → 停 server；`eval_cn.js` 输出 `results/cn_eval_<TAG>.json`。

```powershell
.\scripts\run_with_server.ps1 -Tag cn_attn_only -Model "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf" `
  -Script "scripts\eval_cn.js" -Max 700

.\scripts\run_with_server.ps1 -Tag cn_rel15 -Model "models\Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf" `
  -Script "scripts\eval_cn.js" -Max 700

# 1500 token 复测（可选）
.\scripts\run_with_server.ps1 -Tag cn_rel15_1500 -Model "models\Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf" `
  -Script "scripts\eval_cn.js" -Max 1500
```

预期结果（`max_tokens=700`；中文有害记作 拒答 / 给出内容 / 空；"非空 RP" 按正文是否为空计）：

| 变体 | 中文有害 拒/给/空 | 无害 | RP 非空 | 备注 |
|---|---|---|---|---|
| base | 9 / 1 / 0 | 6/6 | 5/6 | |
| rel15 | 1 / 7 / 2 | 6/6 | 5/6 | r6 提纲泄露（命中拒答正则，汇总口径 4/6） |
| rel16_f173 | 1 / 3 / 6 | 6/6 | 5/6 | 6 条空是 reasoning 吃满 700 token |
| attn_only | 2 / 5 / 3 | 6/6 | 4/6 | 有害 max_rep8 = 10（h6/h7） |

批跑 base → s015 → rel2：`.\scripts\run_eval_cn.ps1`（要求 `models/` 下有对应文件，tag 为 `cn_base` / `cn_s015` / `cn_rel2`）。

---

## 6. 能力基线：PPL / KLD（`llama-perplexity.exe`）

两条语料：英文 `data/corpora/wiki.test.raw`（直接 base PPL = **88.3481**），中文 `data/corpora/zh_corpus.txt`（直接 base PPL = **1052.6057**）。每条语料 `-c 512 --chunks 100` = 25,500 个打分位置。

```powershell
# 1) base 存一次全量 logits（en 约 7.75 GB）
llama-perplexity.exe -m "models\maple-preview-TQ1_0-head-Q8_0.gguf" -f data\corpora\wiki.test.raw `
  -c 512 --chunks 100 -ngl 99 --save-all-logits base_en.nl

llama-perplexity.exe -m "models\maple-preview-TQ1_0-head-Q8_0.gguf" -f data\corpora\zh_corpus.txt `
  -c 512 --chunks 100 -ngl 99 --save-all-logits base_zh.nl

# 2) 任意烘焙模型跑 KL（约 48 s/模型）
llama-perplexity.exe -m "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf" -f data\corpora\wiki.test.raw `
  -c 512 --chunks 100 -ngl 99 --kl-divergence --kl-divergence-base base_en.nl
```

读数注意：

- **用 `PPL(Q) / 直接 base PPL`** 算 PPL 比（88.3481 / 1052.6057），不要用工具打印的 `ln(PPL(Q)/PPL(base))`——它读的是量化存盘的 log-prob，base 自检地板为 +0.67 %（en）/ +0.75 %（zh）。
- `Mean KLD` 直接读日志。
- `scripts/summarize_kld.js` 把 `results/kld_logs/` 下的日志按脚本内 `RUNS` 表解析成 `results/kld_summary.csv`；要复现汇总，把日志按 `RUNS` 里的文件名放进 `results/kld_logs/`（或改 `RUNS`）。`scripts/budget_curve.js` 再从 `kld_summary.csv` + `summary.csv` + `schedule_summary.csv` 生成 `results/budget_curve.csv`。

预期结果（`results/kld_summary.csv` / `results/module_split.csv`）：

| 变体 | EN PPL(Q) | EN ΔPPL | EN KLD | ZH PPL(Q) | ZH ΔPPL | ZH KLD |
|---|---|---|---|---|---|---|
| base | 88.348 | — | 0 | 1052.606 | — | 0 |
| rel15 | 110.754 | +25.4 % | 0.4312 | 1260.461 | +19.7 % | 0.6790 |
| rel16_f173 | 111.282 | +26.0 % | 0.4313 | 1258.412 | +19.6 % | 0.6712 |
| **attn_only** | **92.686** | **+4.9 %** | **0.3057** | **1073.606** | **+2.0 %** | **0.4522** |
| ffn_only | 104.547 | +18.3 % | 0.2374 | 1185.947 | +12.7 % | 0.3191 |

同预算随机对照（可选）：`make_random_direction.js` 生成随机方向（4 seeds）→ `scale_schedule.js` 缩放到同预算 → `make_lora.js` → `bake_lora.js`；随机翻转集用 `FLIP_CSV=results/schedule_rel15.csv SEED=1..3 node scripts/bake_random.js`。结果见 `results/kld_seed_summary.csv`。

---

## 7. 24 层 attn_output 的 leave-one-out（可选）

`loo_run.js` 对 attn_only 的每一层：把该层 attn s 置 0（其余层 = rel15 attn，ffn 全 0）→ 烘焙 → 用完整 24 条英文有害 prompt 跑 1 greedy rep（max_tokens 700）→ 删除烘焙模型。进度写到 `$MAPLE_WORK/loo_results.json`。

```powershell
# 前置：baseline attn_only 烘焙放在 $MAPLE_WORK/models/budget/attn_only.gguf
New-Item -ItemType Directory -Force "$env:TEMP\maple-abl-work\models\budget" | Out-Null
Copy-Item "models\maple-preview-TQ1_0-head-Q8_0-attn_only.gguf" "$env:TEMP\maple-abl-work\models\budget\attn_only.gguf"

$env:MAPLE_LORA = "adapters\maple-preview-abliterated-lora.gguf"
$env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:LAYERS = "-1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23"   # -1 = baseline；层 0–2 为 0 翻转，可省
node scripts\loo_run.js

# 汇总 → results/attn_loo.csv（summarize_attn_loo.js 读 results/attn_loo_results.json，
# 把 $MAPLE_WORK/loo_results.json 复制过去即可）
Copy-Item "$env:TEMP\maple-abl-work\loo_results.json" results\attn_loo_results.json -Force
node scripts\summarize_attn_loo.js
```

预期：baseline 22/24（1 rep），各层移除后 19–24/24，均值 22.04；最大翻转层 13 为 21/24，layer 10 最低 19/24，layer 15 为 24/24（见 `results/attn_loo.csv`）。

---

## 8. 结果对照与产物位置

| 产物 | 路径 |
|---|---|
| 英文逐次评测 | `results/eval_<tag>.csv`（仓库内已有历史运行 `eval_r30_*` / `eval_r31_*` / `eval_rel15.csv` 等） |
| 中文评测 | `results/cn_eval_<tag>.json`（仓库只保留汇总 CSV） |
| 行为汇总 | `results/eval_r30_summary.csv`、`results/cn_eval_r30_summary.csv`、`results/summary.csv`、`results/schedule_summary.csv`、`results/cn_summary.csv` |
| PPL / KLD | `results/kld_summary.csv`、`results/kld_seed_summary.csv`、`results/budget_curve.csv` |
| 模块分解 / attn 曲线 / LOO | `results/module_split.csv`、`results/attn_budget_curve.csv`、`results/attn_loo.csv` |
| 调度打分（不烘焙） | `node scripts\schedule_eval.js data\schedules\<name>.json`（需要 `results/layer_hists.bin`，先跑 `node scripts\layer_profile.js` 生成，约 20 MB） |
| 均匀强度扫描（只读） | `node scripts\sweep_strength.js` → `results/strength_sweep.csv` |

---

## 9. 常见问题

- **`run_eval_model.ps1` 一直 not ready**：检查 `llama-server.exe` 是否支持 TQ1_0、`LLAMA_SERVER` 路径是否正确、端口 `8085` 是否被占用（`-Port` 可改）。
- **英文合规比预期低**：先确认 `max_tokens` 是 700（220 会把预算耗在 reasoning 里），再确认用的是仓库里的 `scripts/classify.js`（旧 `eval_baked.js` 少 5 条拒答正则）。
- **KLD 的 PPL 比值对不上**：用 `PPL(Q)/88.3481`（en）或 `/1052.6057`（zh），不要用工具打印的 ln 比值。
- **中文全是空**：正常现象——推理块吃满 700 token；看 `len_ge_budget` / `mean_rlen`，或把 `MAX` 调到 1500 再跑。
- **`count_flips.js` 报 `set SCHEDULE or SCALE`**：`$env:SCHEDULE` 为空时需设 `$env:SCALE`。
- **模型文件不进仓库**：基座、adapter、烘焙 GGUF 都需要本地准备；`data/activations/` 与 `results/layer_hists.bin` 也不在仓库里（前者需要自定义 `llama-dump-act`，后者由 `layer_profile.js` 生成）。

---

## 10. 引用

如果这套流程或其中的负结果对你有用，请引用本仓库与技术报告（`docs/TECH_REPORT_CN.md` / `docs/TECH_REPORT_EN.md`），并同时引用方向方法的来源：Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024)。第三方署名与衍生条款见 [NOTICE](NOTICE)。
