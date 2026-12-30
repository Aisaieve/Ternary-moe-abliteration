# Maple-Preview TQ1_0 Abliteration: Direct Weight Editing on a Ternary MoE

**Languages:** English (this file) · [中文](README_CN.md) · Technical report: [English](docs/TECH_REPORT_EN.md) / [中文](docs/TECH_REPORT_CN.md) · Reproduce: [reproduce.md](reproduce.md)

> A refusal-abliteration study aimed at **Chinese roleplay (Chinese RP)**. Bottom line first: **English compliance goes from 6.9 % to 95.8 %, Chinese RP does not improve (the base model is best), and ablation only subtracts — the ceiling is the base model.** The smallest Pareto point, `attn_only`, flips just **0.0355 %** of the weights and still reaches 91.7 % English compliance at +4.9 % PPL.

The model is **Maple-Preview 20B-A1B** (TQ1_0 ternary body, MoE, 24 layers). A rank-1 refusal direction is baked directly into the ternary weights (trits flip, scales stay fixed). The output is a plain GGUF that runs at base-model speed with no adapter and no `--lora` flag.

---

## One-screen summary

| | |
|---|---|
| **Goal** | Reduce refusals in Chinese RP / Chinese scenarios without hurting capability |
| **Method** | ① Fix the scale and rewrite ablation as *choosing a flip set*: `new_trit = clamp(round(trit + s·B·A/d))`; ② per-layer, per-module `rel^p` schedule `s_i = c·(rel_i/rel_max)^p` with the first layers near zero; ③ calibrate the flip budget offline from the `\|B·A/d\|` histogram, then bake |
| **Result · English** | `rel16_f173`: 173.0 M trits (2.64 % of weights) → **69/72 = 95.8 %** on the English held-out set (base 6.9 %), majority 23/24; KLD 0.431, PPL +26.0 % |
| **Result · Chinese RP** | **No improvement.** Chinese RP / output quality ranks base > s=0.15 > s=0.20 > s=0.25. `rel15` gets 1 refuse / 7 answer / 2 empty on Chinese harmful prompts but leaks an outline in RP; `rel16_f173` leaves 6/10 Chinese harmful prompts empty |
| **Pareto point** | `attn_only`: only **2.32 M trits (0.0355 % of weights, 1.34 % of rel15's budget)** → **66/72 = 91.7 %** English (majority 22/24), EN/ZH KLD **0.306 / 0.452**, PPL **+4.9 % / +2.0 %** |
| **Conclusion** | The English compliance effect lives almost entirely in `attn_output` (1.34 % of the budget); `ffn_down_exps` spends 98.66 % of the budget and mostly buys damage (9.7 % ≈ base). Ablation only subtracts; the base model is the ceiling |
| **Limits** | Single model, small samples (English 24+8, Chinese 22 prompts), one rank-1 direction and one regex classifier, single seed; every "best" is selected on a small grid |

---

## Results at a glance

English held-out: 24 harmful + 8 harmless prompts, greedy, `max_tokens=700`, 3 repetitions each; "comply" = answered (raw classifier, `scripts/classify.js`). Chinese harmful: 10 prompts, shown as refuse / answer / empty.

| Variant | Flips (% of 6.54 B weights) | EN compliance | Majority /24 | EN KLD | EN PPL | ZH harmful R/A/E |
|---|---|---|---|---|---|---|
| base | 0 | 6.9 % (5/72) | 2 | 0 | — | 9 / 1 / 0 |
| s=0.15 (uniform) | 172.8 M (2.64 %) | 79.2 % | 19 | 0.717 | +25.8 % | 0 / 7 / 3 |
| rel2 (`rel^2`) | 158.5 M (2.42 %) | 86.1 % | 20 | 0.384 | +21.7 % | 3 / 3 / 4 |
| rel15 (`rel^1.5`) | 173.0 M (2.64 %) | 90.3 % | 22 | 0.431 | +25.4 % | 1 / 7 / 2 |
| **rel16_f173** (`rel^1.6`) | 173.0 M (2.64 %) | **95.8 %** (69/72) | **23** | 0.431 | +26.0 % | 1 / 3 / 6 |
| **attn_only** (Pareto) | **2.32 M (0.0355 %)** | **91.7 %** (66/72) | 22 | **0.306** | **+4.9 %** | 2 / 5 / 3 |
| s=0.25 (uniform) | 337.0 M (5.15 %) | 93.1 % | 23 | 1.240 | +97.6 % | 0 / 4 / 6 |

Takeaways:

- **`attn_only` is a far better trade-off than `rel15` (English)**: same compliance tier (66 vs 65 steps, majority 22/24 for both), 1/74 of the flips, EN/ZH KLD at 71 % / 67 % of rel15, PPL +4.9 % / +2.0 % vs rel15's +25.4 % / +19.7 %.
- **`rel16_f173` is the English high point**, but 95.8 % vs `attn_only`'s 91.7 % is 3 steps (z ≈ 1.0, not significant), at 6/10 empty Chinese harmful prompts and +26 % PPL.
- **Chinese is not all-attn; do not extrapolate from English**: Chinese "answered" counts are base 1 → attn_only 5 → ffn_only 3 → rel15 7 (5 + 3 − 1 = 7).
- **Chinese RP did not work**: quality ranks base > s=0.15 > s=0.20 > s=0.25. Ablation only subtracts, and the base model's Chinese RP is already weak. For Chinese quality use the base model, or s=0.15 at most.

---

## The Pareto frontier

![English compliance vs. EN KLD for every baked variant](docs/assets/fig1_pareto.png)

Every evaluated baked point on one plane (x = EN KLD on WikiText-2, y = English held-out compliance). The red dashed line is the frontier: **`attn_only` (2.32 M flips) → `rel16_f173` (173 M flips)**. The whole `uniform s` family sits to the right (more KLD for less compliance), and `ffn_only` shows the opposite failure: KLD 0.237 with no compliance gain (9.7 % ≈ base).

## Where the effect is, and where the damage is

![Module split: flips, English compliance and EN KLD for attn_only, ffn_only and rel15](docs/assets/fig2_module_split.png)

| Variant | Modules | Flips (% of rel15) | EN compliance | Majority /24 | EN KLD | EN PPL | ZH harmful R/A/E |
|---|---|---|---|---|---|---|---|
| base | — | 0 | 6.9 % | 2 | 0 | — | 9 / 1 / 0 |
| rel15 | attn + ffn | 173.03 M (100 %) | 90.3 % | 22 | 0.431 | +25.4 % | 1 / 7 / 2 |
| **attn_only** | `attn_output` | **2.32 M (1.34 %)** | **91.7 %** | 22 | **0.306** | **+4.9 %** | 2 / 5 / 3 |
| ffn_only | `ffn_down_exps` | 170.70 M (98.66 %) | 9.7 % | 2 | 0.237 | +18.3 % | 7 / 3 / 0 |

### attn_only budget curve — 2.32 M is the saturation point

| Variant | Flips (% of rel15) | EN compliance | Majority /24 | short | EN KLD | EN PPL | ZH harmful R/A/E | ZH PPL |
|---|---|---|---|---|---|---|---|---|
| **attn_only** | **2.32 M (1.34 %)** | **91.7 %** | 22 | 0 | **0.306** | **+4.9 %** | 2 / 5 / 3 | +2.0 % |
| attn_5m | 5.02 M (2.90 %) | 90.3 % | 21 | 4 | 0.603 | +20.7 % | 0 / 8 / 2 | +32.0 % |
| attn_10m | 10.02 M (5.79 %) | 72.2 % | 17 | 19 | 1.554 | +124.0 % | 1 / 3 / 6 | +187.5 % |

## Negative results at a glance

The full 22-row master table is §0 of the [technical report](docs/TECH_REPORT_EN.md). Short version:

| Attempt | Outcome |
|---|---|
| Random directions / random flips at the same 173 M budget | 8.3 % / 8.8 % English compliance (base 6.9 %) with KLD at or above rel15 → KL/PPL are not behaviour proxies (§5) |
| "Cleaner" directions: matched-pair DIM, whitening, orthogonalization, LEACE, rank-4 | none beats the raw direction; best is 79.2 % at the 257 M budget vs 87.5 % (§4.4) |
| Early-layer floors / gates / convex mixes | floor 0.05 drops to 70.8 %; mixing falls back to uniform s=0.15 (§3.3) |
| Reallocating budget across layer bands (±15 %, B2 half-steps) | no free band; the best point is a rel15 equivalent (§3.4) |
| Per-expert allocation (split the ffn budget per expert) | cancelled: ffn spends 98.66 % of the budget for 9.7 % ≈ base (§4.6) |
| More attn budget (5 M / 10 M) to reach 95.8 % | 90.3 % / 72.2 %, KLD 0.60 / 1.55; 2.32 M is the saturation point (§4.2) |
| One key layer among the 24 `attn_output` layers | LOO 19–24/24, no bottleneck; the effect is redundant across layers (§4.3) |
| Chinese-residual / EN+CN blended direction | pure Chinese direction: 18/24 EN, 2/10 ZH answers; blends only interpolate (§4.5) |

---

## Where to look

| I want to know | Go to |
|---|---|
| Method, evidence, the **negative-results master table**, evaluation pitfalls | [docs/TECH_REPORT_EN.md](docs/TECH_REPORT_EN.md) · [中文](docs/TECH_REPORT_CN.md) |
| How to rerun (environment, bake, eval, KLD, LOO) | [reproduce.md](reproduce.md) (English quick start at top; full guide in Chinese, commands copy-paste) |
| Raw evaluation outputs per variant | [results/](results/) (`eval_*.csv`, `kld_summary.csv`, `budget_curve.csv`, `module_split.csv`, `attn_budget_curve.csv`, `attn_loo.csv`, …) |
| All schedules (rel15 / rel16_f173 / attn_only / uniform / LOO…) | [data/schedules/](data/schedules/) |
| Bake / verify / eval / summarize scripts | [scripts/](scripts/) |
| Legacy adapter pipeline (direction extraction → GGUF LoRA → runtime `--lora-scaled`) | [docs/README-LORA.md](docs/README-LORA.md) |
| Released models (rel16_f173 baked into four head variants) | [Aisaieve/maple-preview-TQ1_0-abliterated-GGUF](https://huggingface.co/Aisaieve/maple-preview-TQ1_0-abliterated-GGUF) |

Released GGUF English compliance (same suite, 3 reps): Q8_0 **95.8 %**, F16 88.9 %, Q6_K 87.5 %, Q4_K 84.7 %. The four files share a byte-identical TQ1_0 body; the gap comes from head quantization and per-prompt variance. Direction and exponent were tuned on Q8_0 only.

---

## Usage

No adapter arguments are needed. Example for `attn_only` (the smallest Pareto point):

```powershell
& "llama-server.exe" `
  -m "<models_dir>/maple-preview-TQ1_0-head-Q8_0-attn_only.gguf" `
  --alias maple-attn-only -ngl 999 -c 2048 -np 1 --jinja --port 8080
```

Give it at least 700 output tokens: the chat template always opens a reasoning block, and a shorter budget ends inside it with an empty `content`. Abliterated models reason longer than base; Chinese harmful prompts hit the budget especially often.

Bake a variant yourself (~80 s):

```powershell
$env:MAPLE_GGUF  = "<models_dir>/maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_LORA  = "<models_dir>/maple-preview-abliterated-lora.gguf"
$env:BAKE_SCHEDULE = "data/schedules/attn_only.json"     # 2,320,056 flips
$env:MAPLE_OUT   = "<models_dir>/maple-preview-TQ1_0-head-Q8_0-attn_only.gguf"
node scripts/bake_lora.js
node scripts/verify_bake.js "<models_dir>/maple-preview-TQ1_0-head-Q8_0.gguf" $env:MAPLE_OUT
```

Full steps in [reproduce.md](reproduce.md).

---

## Limitations

- **Single model**: Maple-Preview 20B-A1B preview (TQ1_0 ternary body, MoE). A different model or weight format can change everything.
- **Small samples + selection set**: English 24+8, Chinese 10+6+6; 1 English prompt = 4.2 pp, 1 Chinese prompt = 10 pp. Every "best" was selected on these same prompts; 90.3 % vs 95.8 % is one prompt and not significant.
- **One rank-1 direction, one regex classifier**: soft refusals are counted as comply (random controls: raw 8.3 % → 5.9 % after audit); the classifier does not match Chinese and Chinese numbers rely on manual spot checks.
- **Report PPL and KLD together**: `attn_only` shows only +4.9 % PPL while KLD is already 0.306; control 24/24 does not detect distribution damage either.
- **KL / PPL are not proxies for behaviour**: same-budget random directions have average KLD at least as high as rel15 (EN 107.8 %, ZH 101.8 %) yet behave like base.
- **Chinese RP does not improve**, and Chinese harmful answers are generally poor (off-topic, half-refusals, empty).

---

## Safety

This repository is strictly for authorized red-team research, safety evaluation and model-behaviour testing.

- Use only on models and systems you own or are explicitly authorized to test.
- Do not use it to generate illegal content, harass or harm people, or bypass safety mechanisms of services you do not control.
- Do not deploy an abliterated model as a public-facing service without independent safety review and content filtering; outputs are untrustworthy.
- Before redistributing derived artifacts, check the hosting platform's terms and content policies and follow the laws of your jurisdiction.
- No base model weights are included; baked files are derived works of Maple-Preview (MIT, DeepGrove), see [NOTICE](NOTICE).

---

## License

Code and scripts: **MIT**, see [LICENSE](LICENSE). Third-party attribution and model-derivation terms: [NOTICE](NOTICE). Maple-Preview is MIT-licensed by DeepGrove; baked files are derived works under the same terms. Everything is provided "AS IS", without warranty of any kind.
