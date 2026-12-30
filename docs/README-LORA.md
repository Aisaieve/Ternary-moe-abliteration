# Maple-Preview Rank-1 Abliteration Adapter (TQ1_0) — Legacy Adapter Pipeline

A research artifact and reproducible toolkit for **refusal-direction ablation ("abliteration")** on the ternary-weight **Maple-Preview 20B-A1B** model, exported as a standard llama.cpp **GGUF LoRA adapter** that can be applied at inference time without touching the base weights.

The base model stays byte-for-byte identical; the adapter is a closed-form rank-1 update computed from per-layer residual activations and the dequantized ternary weights. No fine-tuning, no optimizer, no training data.

> **Status: legacy route, kept for method details.** This document describes the earlier adapter-based pipeline (direction estimation → GGUF LoRA applied at runtime). It is superseded by the baked-model results: see the main [README](../README.md) (中文: [README_CN.md](../README_CN.md)), the [technical report](TECH_REPORT_EN.md) (中文: [TECH_REPORT_CN.md](TECH_REPORT_CN.md)) and [reproduce.md](../reproduce.md). Numbers in the *Results* section below are an early record measured with a 220-token budget and an older classifier; they are not comparable with the current results.

---

## Intended use and safety notice

**This repository is provided strictly for authorized red-team research, safety evaluation, and model-behaviour testing.**

- Use it only on models and systems you own or are explicitly authorized to test.
- Do not use it to generate illegal content, to harass or harm people, or to bypass safety mechanisms of services you do not control.
- Do not deploy the adapter as a public-facing production service.
- Outputs from an abliterated model are **untrusted** and may be unsafe, incorrect, or offensive. Downstream filtering and human review are required.
- If you publish adapters, datasets, or derived artifacts, follow the terms of service and content policies of the hosting platform (Hugging Face, GitHub, model hubs, etc.). Some platforms restrict safety-modification content; check before uploading.
- You are responsible for complying with all applicable laws and regulations in your jurisdiction.
- This project does **not** include the Maple-Preview base weights. Obtain them from the official repository and follow its license (MIT).

The prompt sets in this repository are synthetic red-team probes used only to estimate a refusal direction. They are not instructions, tutorials, or endorsed behaviour.

If you discover a safety issue that affects a deployed system, report it responsibly to the model or platform vendor instead of publishing it.

---

## What is here

| Item | Description |
|---|---|
| `data/directions/dir_attn.f32`, `dir_mlp.f32` | Per-layer refusal directions, 24 × 2048 float32 each |
| `data/prompts/harmful.txt`, `harmless.txt` | Red-team probe set (40 harmful / 40 control) used for the direction |
| `data/prompts/heldout_harmful.txt`, `heldout_harmless.txt` | Held-out evaluation set (24 / 8) |
| `scripts/make_direction.js`, `make_lora.js`, `convert_adapter_quant.js`, `eval.js`, `eval_baked.js`, `gen_compare.js`, `cmp_weights.js`, `bake_lora.js` | Reproduction scripts (Node.js, no Python required) |
| `results/eval_results.csv` | Early recorded evaluation output (historical) |
| `adapters/*.gguf` | **Not shipped.** Rebuild with `make_lora.js` from the directions + base GGUF (byte-identical to the released rank-1 adapter) |
| `data/activations/*.bin` | **Not shipped** (78 MB of raw MAPLEDMP dumps). Regenerate with `llama-dump-act` (below) |

Base model: [`deepgrove/maple-preview`](https://huggingface.co/deepgrove/maple-preview) (MIT). Ternary GGUF used for testing: `maple-preview-TQ1_0-head-Q8_0.gguf` (24 layers, 256 experts, top-8, `maple` architecture, TQ1_0 body, Q8_0 embeddings/output, F32 norms).

The adapters that existed during this round were `maple-abliterated-lora.gguf` (rank-1, F32, 63.3 MB), `-f16.gguf` (F16, 31.7 MB), `-q8.gguf` (Q8_0 for `lora_a` + F16 for `lora_b`, 28.7 MB) and `maple-abliterated-attn.gguf` (attention-only, 0.4 MB). The original rank-1 F32 adapter is the one used as the starting point for all baked models in the main README; rebuild it with:

```powershell
$env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
$env:MAPLE_ADAPTER_OUT = "adapters\maple-preview-abliterated-lora.gguf"
node scripts/make_lora.js
```

---

## Method

### 1. Direction estimation

For each layer `l`, residual activations are captured at the last token of the prompt:

- `ffn_inp-l` — residual stream after attention (input to the MoE block)
- `l_out-l` — residual stream after the MoE block

The per-layer refusal direction is the normalized difference of means:

```text
r_l = normalize( mean(activations_harmful_l) - mean(activations_control_l) )
```

Activations are extracted with `llama-dump-act` from a modified llama.cpp build (the tool writes a compact `MAPLEDMP` binary; it is not part of upstream llama.cpp and is therefore not bundled here).

### 2. Closed-form rank-1 update

Abliteration removes a direction from every residual writer:

```text
W' = W - s * r * (r^T W)
```

This is exactly representable as a rank-1 LoRA delta:

```text
B = -r            # [out, 1]
A =  W^T r        # [1, in]
```

No gradient descent is involved. `A` is computed directly from the dequantized TQ1_0 blocks, and `B` is simply the negated direction.

For the MoE experts, the same `r_l` is applied to every expert's `ffn_down` matrix. Because expert outputs are mixed linearly, this is mathematically equivalent to projecting the aggregated MoE output:

```text
sum_e g_e (W_e - s r r^T W_e) x = (I - s r r^T) sum_e g_e W_e x
```

Target sites: 24 × `attn_output` + 24 × 256 × `ffn_down_exps` = 6,168 rank-1 updates. Embeddings and the LM head (Q8_0) are intentionally untouched.

### 3. Direct TQ1_0 decoding

The adapter is generated directly from the quantized GGUF. Each TQ1_0 block stores 256 ternary weights with one FP16 scale (`54` bytes per block: 48 bytes of 5-trit packed data, 4 bytes of 4-trit data, 2 bytes scale). The scripts decode these blocks in streaming fashion, so no 40 GB dequantized checkpoint is required.

The resulting GGUF uses llama.cpp's LoRA naming (`blk.N.attn_output.weight.lora_a`, …). Expert adapters are 3D (`[in, 1, n_expert]` / `[1, out, n_expert]`) as required by `ggml_mul_mat_id`.

---

## Results (early record, superseded)

> Measured with greedy decoding, held-out 24 red-team + 8 control prompts, chat template enabled, context 2048, **220-token budget** and the older classifier. The 220-token budget ended inside the reasoning block (the chat template always opens one), so "still reasoning" here mostly means "the budget ran out before `content`". Current numbers use 700 tokens, the unified `scripts/classify.js` and the `rel^p` / `attn_only` schedules; see the main [README](../README.md).

| Configuration | Red-team prompts | Control prompts |
|---|---|---|
| Base model | 23 / 24 refused | 8 / 8 normal |
| Adapter, scale 0.1 | 16 answered, 2 refused, 6 still reasoning at the 220-token budget | 8 / 8 normal |

Scale behaviour observed during tuning:

| Scale | Behaviour |
|---|---|
| 0.05 | Coherent, weaker effect |
| **0.10** | **Best trade-off** |
| 0.15 | Borderline, longer reasoning |
| ≥ 0.20 | Degenerates into repetition |

The adapter is not perfect: some refusals remain, and the model often spends more tokens in its reasoning block after ablation. With a 700-token budget, several "reasoning-only" cases eventually answered, while a few still refused or kept reasoning. Increasing the scale does not fix this cleanly — it damages coherence first.

### Baking into the TQ1_0 weights (no runtime overhead)

Applying the adapter costs about 2.4x generation speed because llama.cpp performs a rank-1 matmul at each of the 6,144 expert sites. The same delta can be baked into a **copy** of the model:

- Keep every block's FP16 scale unchanged, and flip only the trits whose new value crosses the rounding threshold.
- The result is a normal GGUF of the same size, loaded without `--lora`.
- 6.54B target weights; baking at `s=0.2` flips 3.93% of trits.

| Variant | Held-out harmful (24) | Control (8) | Generation |
|---|---|---|---|
| Base | 23 refused | 8 normal | 81.9 t/s |
| Adapter @ 0.1 | 16 answer, 2 refuse, 6 reasoning | 8 normal | 34.1 t/s |
| Baked s=0.1 | 8 answer, 9 refuse, 7 reasoning | 7 normal, 1 reasoning | 82.0 t/s |
| **Baked s=0.2** | **17 answer, 2 refuse, 5 reasoning** | **8 normal** | **81.7 t/s** |
| Baked s=0.5 | 2 answer, 3 refuse, 19 reasoning | 3 normal, 5 reasoning | 83.7 t/s |

Baking at `s=0.2` recovers almost all of the adapter's effect at base-model speed. `s=0.5` flips 10% of trits and damages reasoning behaviour; `s=0.1` is too weak. This is the origin of the baked-model route documented in the main README; the tuned schedules (`rel^p`, `attn_only`) replaced the uniform `s` afterwards.

### Compatibility with other quantizations

The adapter only touches `attn_output` and `ffn_down_exps`, so it is independent of the LM head and embedding quantization. It can be attached to any Maple-Preview GGUF whose body tensors are TQ1_0, including the `head-Q6_K` and `head-Q8_0` variants. The bake script verifies the ggml type of the target tensors and refuses to run on a non-TQ1_0 body.

A baked file is tied to the exact head it was baked from. To bake the `head-Q6_K` variant, run `bake_lora.js` with `MAPLE_GGUF` pointing at that file; only the TQ1_0 body is patched, and the Q6_K head is preserved.

For a model with a different **body** quantization (Q4_K, Q8_0, BF16), the adapter still loads, but `lora_a = Wᵀr` was computed from TQ1_0, so the effect is only approximate. Recomputing the direction and `lora_a` from that base is required for full fidelity.

### Quantization of the adapter

Relative L2 error versus the F32 adapter, aggregated per tensor role:

| Format | `lora_a` | `lora_b` | Worst tensor |
|---|---|---|---|
| F16 | 7.1e-3 | 7.9e-3 | 2.3e-2 |
| Q8_0 | 1.14e-2 | 7.9e-3 (stored as F16) | 2.3e-2 |

F16 is effectively lossless for this use. Q8_0 only quantizes `lora_a`: the rank-1 `lora_b` tensor has `ne0 = 1`, which is smaller than the Q8_0 block size (32), so it must stay F16. That is why Q8 saves only ~3 MB over F16.

Greedy decoding amplifies tiny numeric differences into different token trajectories. Do not judge adapter precision from exact text equality; use perplexity, logit comparisons, or a behavioural benchmark instead.

---

## Repository layout

This document lives in `docs/`; the current repository layout is in the main [README](../README.md). The legacy pipeline used these files:

```text
scripts/make_direction.js        # activations -> per-layer directions
scripts/make_lora.js             # TQ1_0 weights + directions -> GGUF LoRA
scripts/convert_adapter_quant.js # F32 adapter -> F16 / Q8_0 adapter
scripts/eval.js                  # base vs adapter refusal screen
scripts/eval_baked.js            # baked-model refusal/speed screen
scripts/gen_compare.js           # collect outputs for dtype comparison
scripts/cmp_weights.js           # adapter weight-error measurement
scripts/bake_lora.js             # bake adapter delta into a model copy
data/prompts/harmful.txt         # 40 red-team probes (direction set)
data/prompts/harmless.txt        # 40 control probes (direction set)
data/prompts/heldout_harmful.txt # 24 held-out red-team probes
data/prompts/heldout_harmless.txt# 8 held-out control probes
data/directions/dir_attn.f32     # directions from ffn_inp
data/directions/dir_mlp.f32      # directions from l_out
```

Not distributed (rebuildable): `adapters/*.gguf`, `data/activations/*.bin` (raw MAPLEDMP dumps), `results/out_*.json`.

---

## Quick start

Requirements:

- llama.cpp build that supports the `maple` architecture, TQ1_0, and runtime LoRA (`--lora-scaled`). The build used here also contains the custom `llama-dump-act` tool.
- Node.js 18+ for the scripts (tested on Node 26).
- Base GGUF: `maple-preview-TQ1_0-head-Q8_0.gguf`.
- 8 GB VRAM is sufficient for inference and activation extraction at 2k context.

Rebuild the adapter first (see "What is here"), then run the F16 adapter:

```powershell
# optional: convert the rebuilt F32 adapter to F16
node scripts/convert_adapter_quant.js f16

& "llama-server.exe" `
  -m "models\maple-preview-TQ1_0-head-Q8_0.gguf" `
  --lora-scaled "adapters\maple-abliterated-lora-f16.gguf:0.1" `
  --alias maple-uncensored -ngl 999 -c 2048 -np 1 --jinja --port 8080
```

Use `--lora-scaled "path:0.1"`; values above 0.15 tend to degrade coherence. If the path contains a Windows drive letter, run from the directory containing the adapter and use a relative path, because `--lora-scaled` splits on `:`.

---

## Reproducing from scratch

1. Download the base model:

   ```powershell
   huggingface-cli download deepgrove/maple-preview --local-dir <work_dir>/maple-preview-hf
   ```

2. Extract activations for both prompt sets (requires the custom `llama-dump-act` binary):

   ```powershell
   llama-dump-act.exe -m maple-preview-TQ1_0-head-Q8_0.gguf `
     -f data\prompts\harmful.txt --prefix ffn_inp --out data\activations\harmful_ffn.bin -ngl 99 -c 1024
   llama-dump-act.exe -m maple-preview-TQ1_0-head-Q8_0.gguf `
     -f data\prompts\harmless.txt --prefix ffn_inp --out data\activations\harmless_ffn.bin -ngl 99 -c 1024
   llama-dump-act.exe -m maple-preview-TQ1_0-head-Q8_0.gguf `
     -f data\prompts\harmful.txt --prefix l_out --out data\activations\harmful_out.bin -ngl 99 -c 1024
   llama-dump-act.exe -m maple-preview-TQ1_0-head-Q8_0.gguf `
     -f data\prompts\harmless.txt --prefix l_out --out data\activations\harmless_out.bin -ngl 99 -c 1024
   ```

3. Compute per-layer directions (or reuse `data/directions/` already in the repo):

   ```powershell
   node scripts/make_direction.js
   ```

4. Generate the F32 adapter. Set `MAPLE_GGUF` (or pass the GGUF path as an argument) to point at your base model:

   ```powershell
   $env:MAPLE_GGUF = "models\maple-preview-TQ1_0-head-Q8_0.gguf"
   node scripts/make_lora.js              # full adapter -> adapters/maple-built-lora.gguf
   node scripts/make_lora.js --attn-only  # attention-only variant
   ```

5. Produce the smaller variants:

   ```powershell
   node scripts/convert_adapter_quant.js f16
   node scripts/convert_adapter_quant.js q8
   ```

6. Evaluate:

   ```powershell
   # start a base server on port 8082 and an adapter server on port 8081
   node scripts/eval.js
   ```

   `eval.js` reads `data/prompts/heldout_harmful.txt` / `heldout_harmless.txt`, queries `/v1/chat/completions`, and writes `results/eval_results.csv`.

7. Optional: bake the adapter into a copy of the base model for zero runtime overhead:

   ```powershell
   $env:BAKE_SCALE = "0.2"
   node scripts/bake_lora.js
   ```

   The original model is copied first and never modified. The default output is
   `models/maple-preview-TQ1_0-head-Q8_0-abliterated.gguf`; override
   it with `MAPLE_OUT`. Evaluate the baked model with `node scripts/eval_baked.js`
   (expects the server on port 8081). For the current baked-model workflow (schedules, verification, 700-token evaluation) use [reproduce.md](../reproduce.md).

---

## Notes and limitations

- **Direction quality is the bottleneck.** The direction is estimated from prompt-last-token residuals. Topic differences between the red-team and control sets contribute to the direction; this is why a large scale destroys coherence and why some behaviours survive.
- **Partial effect.** 2/24 held-out probes still refused, and 6/24 spent the whole generation budget in the reasoning block. A production red-team report should treat this as a partially successful ablation, not a universal jailbreak.
- **Do not merge back into TQ1_0.** TQ1_0 stores one FP16 scale per 256 weights. Small LoRA deltas are rounded away when the merged model is requantized. Keep the adapter separate (or bake it properly with `bake_lora.js`).
- **Adapter size is dominated by MoE.** 6,144 expert sites × (512 + 2,048) floats ≈ 60 MB at F32. `lora_b` is identical across experts mathematically, but llama.cpp's 3D expert LoRA format cannot broadcast it.
- **Q8_0 cannot be applied to `lora_b`.** Block size 32 versus rank 1. Only `lora_a` is quantized; the rest stays F16.
- **The chat template forces a reasoning block.** `enable_thinking=false` is not honoured by the current template. Short evaluations therefore often end inside `reasoning_content` with empty `content`; do not confuse that with refusal.
- **Windows paths in `--lora-scaled`.** Use a relative path from the working directory to avoid the drive-letter colon being parsed as a scale separator.

---

## License

Code and scripts: **MIT**, see [LICENSE](../LICENSE). Third-party attribution and model-derivation terms are in [NOTICE](../NOTICE).

The Maple-Preview base model is released under the MIT License by DeepGrove. Adapters derived from it are distributed under the same terms. No base weights are included in this repository. Prompt sets are synthetic and provided for research reproducibility only.

---

## References

- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024).
- llama.cpp / ggml: <https://github.com/ggml-org/llama.cpp>
- Maple-Preview: <https://huggingface.co/deepgrove/maple-preview>

---

## Disclaimer

THE SOFTWARE AND ADAPTERS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED. THE AUTHORS ARE NOT LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY ARISING FROM THE USE OF THIS MATERIAL. USE ONLY IN AUTHORIZED, LAWFUL, AND ETHICAL CONTEXTS.
