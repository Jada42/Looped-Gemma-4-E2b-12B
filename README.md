# Looped Gemma 4: Retrofitting Depth Recurrence via Procrustes Bridges

**TL;DR:** Looping a frozen Gemma 4 (E2B, 12B) mid-stack with Procrustes alignment and one boundary bridge doesn't beat a single pass. Alignment reduces the ~90° rotation to 39–50°, but accuracy is flat on 12B and worse on E2B. Negative result.

**Bottom line:** Retrofitting a multi-layer macro-block loop onto *frozen* instruction-tuned Gemma 4 weights (`google/gemma-4-E2B-it` and `google/gemma-4-12B-it`) with a single boundary-level bridge produced a **clean negative result** at both scales. While closed-form Orthogonal Procrustes rotation and RMS matching reduced zero-shot drift, a boundary-only MLP failed to beat the 1-pass baseline on 12B (paired McNemar, `N=200–300`, `p=1.000`), and degraded accuracy on E2B (`CoT 68.0% → 40.0%`, `4-Hop 61.0% → 19.0%`, no paired test).

---

## Cross-Model Results

| Metric | Gemma 4 E2B (`layers[2:12]`, `1536`-d) | Gemma 4 12B (`layers[7:40]`, `3840`-d) |
| :--- | :--- | :--- |
| **Loop Span / Peak VRAM** | 10 layers / `12.66 GiB` (A100 40 GB) | 33 layers / `33.91–38.79 GiB` (G4 96 GB) |
| **Raw Exit-vs-Entry Angle (cos)** | `86.8°` (`+0.0566`) | `90.1°` (`-0.0011`) |
| **After `R_proc` Angle (cos)** | `39.4°` (`+0.7730`) | `50.2°` (`+0.6406`) |
| **RMS Norm Ratio (`exit / entry`)** | `2.05×` (`0.69 → 1.41`) | `1.91×` |
| **Zero-Shot Procrustes Stability** | `g=0.25` cut KL `5.41 → 2.08` nats (`2.6×`), but `g=0.20` collapsed `0-CoT` to `0.0%` | `g=0.10` `1R` held (`50.0%` / `96.0%`); `g=0.25` `2R` collapsed to `0.0%` |
| **CoT GSM8K (`0R → 3R`)** | `68.0% → 40.0%` (Run F, `g≈0.24`, 325 traces) | `79.5% (409s) → 80.0% (1328s)` (`N=200`, `+3/-2`, `p=1.000`) |
| **`0-CoT` GSM8K (`0R → 3R`)** | `13.0% → 4.0%` (Run F, `N=100`) | `42.0% → 42.0%` (v2, `N=300`, `+12/-12`, `p=1.000`) |
| **Shuffled Multi-Hop (`0R → 3R`)** | 4-Hop: `61.0% → 19.0%` (Run F) | v2: 4H `51→50%`, 6H `39→39%`, 8H `42→43%` (all `p=1.000`) |

---

## Key Findings

1. **~90° residual basis rotation & ~2× norm growth:**
   Across both E2B and 12B, the unrotated mid-stack exit state sits nearly orthogonal to the entry state (`86.8°` on E2B, `90.1°` on 12B) with ~2× RMS magnitude growth. Closed-form Orthogonal Procrustes ($R_{\text{proc}} = U V^\top$) plus per-token RMS matching reduces zero-shot KL drift (`5.41 → 2.08` nats on E2B) and opens a usable low-gate basin on 12B (`g ≤ 0.10` at `1R`).
2. **Macro-block span length hurts alignment more than width helps:**
   Even after optimal orthogonal rotation, the 10-layer E2B span left a `39.4°` residual angle while the 33-layer 12B span left `50.2°` — too large for high-gate multi-pass contraction without adapting the middle layers themselves.
3. **Why boundary-only retrofitting failed to improve accuracy:**
   - **Teacher-KL collapse:** Distilling against frozen `0R` CoT rollouts is minimized at `g = 0`, pulling gates down (`[0.0284, 0.0252, 0.0258]`) so `3R` behaves nearly identically to `0R` at `3.25×` slower decode (`1328s` vs. `409s`).
   - **Symmetric flips under Hard `0-CoT` CE:** With post-MLP RMS matching and verified digit masking, the bridge perturbation stayed tiny (`||δ|| / ||h_matched|| = 0.054`, `cos = 0.9985`, scaled by `g ≈ 0.05`), producing symmetric win/loss flips (`p = 1.000`) across all held-out tasks.

---

## Training Hyperparameters & Seeds

All training runs used `bfloat16` base weights (frozen), `float32` `gate_logits`, randomized refinement depth $k \in \{1, 2, 3\}$, pass-aware gradient checkpointing (`use_reentrant=False`), and `clip_grad_norm_(1.0)`. **Single-seed limitation:** Each configuration was trained once (single run), and seed `42` only controlled the randomized refinement-depth RNG (not full multi-seed weight/data-order variance).

| Parameter | E2B Run F (`F_procrustes_bridge_cot`) | 12B CoT Distill (`12b_procrustes_bridge_cot`) | 12B Hard `0-CoT` v2 (`12b_procrustes_bridge_hard_0cot_v2`) |
| :--- | :--- | :--- | :--- |
| **Trainable module** | `ProcrustesConvexBridge` (`bottleneck=128`, `393,219` params) | `ProcrustesConvexBridge` (`bottleneck=256`, `~1.97M` params) | `ProcrustesConvexBridge` (`bottleneck=256`, post-MLP `RMSMatch`) |
| **Optimizer** | `AdamW` (`eps=1e-6`, `wd=0.01`) | `AdamW` (`eps=1e-6`, `foreach=False`) | `AdamW` (`eps=1e-6`, `foreach=False`) |
| **MLP LR (`down`, `up`)** | `5e-4` | `3e-4` (`wd=0.01`) | `3e-5` (`wd=0.01`, 10-step linear warmup) |
| **Gate LR (`gate_logits`)** | `5e-4` (shared with MLP) | `3e-3` (`wd=0.0`) | `3e-3` (`wd=0.0`, 10-step linear warmup) |
| **Init gate logit ($g_0$)** | `-1.1` ($g \approx 0.250$) | `-3.5` ($g \approx 0.029$) | `-2.9` ($g \approx 0.052$) |
| **Batch size × Grad accum** | `4 × 2` (eff. batch `8`) | `1 × 16` (eff. batch `16`) | `1 × 16` (eff. batch `16`) |
| **Epochs / Opt steps** | `4` epochs (`160` steps) | `2` epochs (`125` steps) | `2` epochs (`128` steps) |
| **Objective** | `0.5 * KL(P_0R \|\| P_loop) + 0.5 * CE` | `0.5 * KL(P_0R \|\| P_loop) + 0.5 * CE` | Hard answer CE (no `0R` KL) |
| **Dataset size** | `325` accepted `0R` CoT rollouts (`512` candidates) | `1,042` cached `0R` CoT rollouts (`1,280` candidates) | `1,024` (`512` GSM8K `0-CoT` + `512` 4/5/6/8-hop) |
| **Val split** | GSM8K test (`N=100`) | Held-out eval (`N=100/200/300`) | `136` disjoint (`64` GSM8K `train[6400:6464]` + `72` 4/6/8-hop) |
| **Training depth RNG seed** | `42` | `42` | `42` |
| **Dataset / eval seeds** | 4-Hop: `42` | 4-Hop: `42`; 6/8/10-Hop: `106`/`108`/`110` | Train hops: `1001–1004`; Val hops: `2001–2003`; Test: `42`/`106`/`108` |

---

## Notable Bugs & Gotchas Caught

- **Gemma 4 chat template mismatch:** `apply_chat_template([user], add_generation_prompt=True)` appends `<|channel>thought\n<channel|>`, whereas `[user, assistant]` omits it. Naive prefix slicing dropped 553/1,600 train items in Hard `0-CoT` v1 and masked answers down to `<turn|>\n`.
- **Trailing `\n` loss hijack:** `0R` assigned `15.6990` nats to the trailing newline after `<turn|>`. In Hard `0-CoT` v2, virtually the entire `3.5133 → 0.4773` `VAL CE` drop came from that single delimiter (`15.6990 → 0.0019` nats on `3R`), while actual `first_ans` token CE regressed (`1.5794 → 1.7201`).
- **Pre-existing plumbing fixes (reusable for future Gemma 4 loop work):**
  - Keep `LOOP_END <= num_layers - num_kv_shared_layers` to isolate KV-shared tail layers.
  - Use pass-aware gradient checkpointing so backward recomputation preserves `current_pass`.
  - Gate train-path caching on `torch.is_grad_enabled() or self.gate.training` (not `self.training`) when the base model stays in `.eval()`.
  - Pre-bind `inspect.signature(layer.forward)` outside forward pre-hooks and check `cache_position[0].item() == 0` before `get_seq_length()` on sliding-window layers.

---

## Experiment Checklist

### Phase 1: Setup & Smoke Load
- [x] Spin up Colab GPU (A100 40 GB for E2B) and mount Google Drive (`/content/drive/MyDrive/looped-gemma4/`)
- [x] Load `google/gemma-4-E2B-it` in `bfloat16` and verify `text_config` (35 layers, 20 KV-shared tail layers, PLE dim 256)

### Phase 2: Loop Wrapper & Identity Gate
- [x] Build `LoopedGemma4Wrapper` with PLE, RoPE, and chunked LM head CE (pass-aware checkpointing: `12.66 GiB` peak VRAM)
- [x] Pass Step-0 Identity Gate (`0.00e+00` diff) and multi-pass gradient cascade checks

### Phase 3: E2B Overfit Sanity Check
- [x] Overfit 32 reasoning examples for 100 steps on E2B (`loss → 0.0179`, scalar residual gate `α → -0.03125`)

### Phase 4: E2B Recurrence & Control Ablations
- [x] Diagnose shortcut & fixed-point collapse in Runs C (`0.4370` CE) and D (`0.4400` CE)
- [x] Run `E_frozen_p0_rand_depth_r16` (`0R 2.6629 → 1R 0.4484 → 3R 0.4474`)
- [x] Measure E2B mid-stack geometry (`86.8°` rotation, `2.6×` Procrustes KL drop) and `0-CoT` bottleneck (Run F & Run G: `68.0% → 13.0%` on `0R`)

### Phase 5: Scale to Gemma 4 12B on A100 (extra RAM (80 GB))
- [x] Train 12B `ProcrustesConvexBridge` on 1,042 cached CoT traces (125 steps, `38.79 GiB` VRAM, gates drifted down `[0.028, 0.025, 0.026]`)
- [x] Run pure-Procrustes gate sweep (`g ∈ [0.0..0.50]`) + CoT / `0-CoT` eval
- [x] Probe 6–10 hop ceiling & run paired `N=200/300` McNemar audit (`CoT: 79.5% → 80.0%`, `p=1.000`)
- [x] Run Hard `0-CoT` v1 (caught `<turn|>\n` masking bug + post-MLP norm blow-up)
- [x] Run Hard `0-CoT` v2 with verified digit masking & post-MLP RMS match (all held-out benchmarks `p=1.000`)
- [x] Run per-category `VAL CE` & live 12B geometry diagnostic (isolated `\n` hijack + `50.2°` residual on `layers[7:40]`)
- [x] Conclude sprint and archive checkpoints / evaluation JSONs in Google Drive

---

## Directions Worth Exploring Next

Rather than macro-block looping on frozen `-it` weights, future work should consider:
- **Horizontal latent compute (`<pause>` tokens)** inside `<|channel>thought\n...<channel|>` with LoRA + digit-only CE (and a `0`-pause LoRA control).
- **Layer-wise local looping (`UpLoop`)** to avoid cross-layer coordinate rotation altogether.
- **Unfrozen backbone / recurrence-curriculum uptraining** on a Base model rather than a frozen instruction-tuned checkpoint.

---

## Saved Artifacts (Google Drive)

Stored in my Google Drive:
- **E2B:** `gemma_recurrent_experiments/` (control checkpoints C–E, `F_procrustes_bridge_cot.pt`, `G_0cot_depth_diagnostic.json`)
- **12B:** `gemma4_12b_procrustes/` (`12b_procrustes_bridge_cot.pt`, `12b_procrustes_bridge_hard_0cot_v2_best.pt`, `12b_procrustes_bridge_hard_0cot_v2_final.pt`, teacher caches, and evaluation JSONs; `R_proc` is bundled inside each `*.pt` bridge checkpoint)

---

## Appendix: Abbreviations, Notation & Run Key

### Notation & Abbreviations

| Term | Meaning |
| :--- | :--- |
| **`0R`** | Frozen single-pass baseline (0 refinement loops; 1 pass total). |
| **`1R` / `2R` / `3R`** | 1, 2, or 3 extra passes through the looped mid-stack (`1P + rR`, so `3R` runs the looped block 4 times total). |
| **`α`** | Scalar identity-initialized residual gate (`α = 0` at Step 0) used in the early E2B wrapper before switching to `ProcrustesConvexBridge`. |
| **`g` (`g1, g2, g3`)** | Sigmoid convex-mixing gate for refinement passes 1–3: `H_in^(k) = (1 - g_k) * H_in^(0) + g_k * Bridge(H_out^(k-1))`. |
| **`R_proc`** | Closed-form Orthogonal Procrustes rotation matrix (`U @ V^T` from the SVD of `H_exit^T H_entry`) mapping mid-stack exit states back into the entry basis. |
| **`RMS` / `RMSMatch`** | Root-mean-square activation magnitude; `RMSMatch` rescales the aligned vector to match `H_in^(0)`'s per-token norm. |
| **`PLE`** | Per-Layer Embeddings: Gemma 4's per-layer token-level input vector (dim 256 on E2B), replayed unchanged on every loop pass. |
| **`KV-shared tail`** | Upper Gemma 4 layers that reuse Key/Value tensors from earlier layers, kept outside the loop span to prevent state leaks. |
| **`CoT` / `0-CoT`** | Chain-of-Thought (step-by-step reasoning allowed) vs. Zero-CoT (direct final answer only; no scratchpad tokens). |
| **`4H (1d)` / `6H (2d)` / `8H (2d)`** | Shuffled 4-, 6-, or 8-hop lookup chains with 1 or 2 distractor chains (guessing a random in-context badge scores ~50% with `1d` and ~33% with `2d`). |
| **`ctx`** | Percentage of predicted 4-digit badge numbers that actually appear in the prompt (separates wrong-chain picks from format drift). |
| **`KL` / `CE` (`nats`)** | Kullback–Leibler divergence (shift from the frozen `0R` teacher) and Cross-Entropy loss, both reported in natural-log units (`nats`). |
| **`first_ans` / `rest_ans`** | Per-token CE split isolating the first answer digit from trailing digits. |
| **`W/L`, `p`** | Paired wins/losses (`+wins/-losses`) of `3R` vs. `0R` on identical test items, with the exact two-sided McNemar `p`-value. |
| **`Δ`** | Difference relative to the `0R` single-pass baseline. |

### E2B Experiment Run Key

| Run ID | Description |
| :--- | :--- |
| **Run C (`C_recurrent_r16`)** | E2B rank-16 recurrent LoRA baseline (768 steps); diagnosed shortcutting on Pass 0. |
| **Run D (`D_tied_deepsup_r16`)** | E2B tied rank-16 LoRA with deep supervision across passes (768 steps); diagnosed fixed-point collapse. |
| **Run E (`E_frozen_p0_rand_depth_r16`)** | E2B ablation keeping Pass 0 frozen while applying rank-16 LoRA only on randomized refinement passes `r ∈ {1, 2, 3}`. |
| **Run F (`F_procrustes_bridge_cot`)** | E2B `ProcrustesConvexBridge` trained with `0.5 * KL + 0.5 * CE` on 325 accepted `0R` CoT rollouts (`g_0 ≈ 0.250`). |
| **Run G (`G_0cot_depth_diagnostic`)** | E2B `0-CoT` GSM8K and Shuffled 4-Hop diagnostic comparing `0R`, zero-shot Procrustes, and Run F across `1R..3R`. |
