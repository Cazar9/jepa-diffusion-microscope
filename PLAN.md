# PLAN — JEPA Diffusion Microscope (H3)

## Hypothesis
When decoded by an identical Conditional Rectified Flow (diffusion) decoder on held-out natural images (Oxford-IIIT Pet, 64×64), **I-JEPA** (`ViT-H/14`) embeddings will retain significantly higher **semantic consistency**, **low-frequency global structure**, and **foreground-to-background information ratio** while leaving **high-frequency pixel textures** less constrained (higher fine-scale cross-sample variance relative to semantic fidelity) than **MAE** (`ViT-H/14`) embeddings—exposing a measurable step-by-step crossover across denoising timesteps $t \in [1 \to 0]$.

---

## 1. Baseline (MAE Representation + Flow Decoder)
- **Frozen Encoder:** `facebook/vit-mae-huge` (ViT-H/14, 32 layers, `hidden_size=1280`, `patch_size=14`, pretrained on ImageNet-1K via masked pixel reconstruction).
- **Feature Extraction Protocol:** Set `config.mask_ratio = 0.0` at inference so all 256 patches are visible; drop the CLS token (`last_hidden_state[:, 1:, :]`); mean-pool over the 256 spatial patch tokens to obtain $e \in \mathbb{R}^{1280}$; standardize per-dimension using training-set mean/std (`z-score`).
- **Conditional Decoder:** Compact 64×64 Conditional UNet (~12M params; base channels `64`, channel multipliers `[1, 2, 4]`, ResBlocks with AdaGN conditioning on sinusoidal timestep $t$ + 2-layer MLP-projected $c \in \mathbb{R}^{1280}$, self-attention at 16×16 and 8×8) trained with **Rectified Flow (OT-CFM)** loss:
  $$x_t = (1-t)x_0 + t x_1,\qquad x_1\sim\mathcal{N}(0,I),\qquad t\in[0,1]$$
  $$\mathcal{L}(\psi)=\mathbb{E}_{t,x_0,x_1}\left[\left\|v_\psi(x_t,t,c)-(x_1-x_0)\right\|_2^2\right]$$
  with 10% random conditioning dropout ($c \leftarrow \mathbf{0}$) to enable both unconditional reference sampling ($\varnothing$) and CFG evaluation.

## 2. Proposed Variant (I-JEPA Representation + Identical Flow Decoder)
- **Frozen Encoder:** `facebook/ijepa_vith14_1k` (ViT-H/14, 32 layers, `hidden_size=1280`, `patch_size=14`, pretrained on ImageNet-1K via latent representation prediction).
- **Feature Extraction Protocol:** Identical 224×224 preprocessing; I-JEPA has no CLS token (`last_hidden_state` is `[B, 256, 1280]`); mean-pool over the 256 spatial patch tokens to obtain $e \in \mathbb{R}^{1280}$; identical training-set per-dimension standardization.
- **Conditional Decoder:** Byte-for-byte identical UNet architecture, initialization scheme, Rectified Flow objective, and training loop as the MAE baseline. **The only changed variable is the pretraining objective of the frozen ViT-H/14 encoder (Pixel MAE vs. Latent I-JEPA).**

## 3. Controlled Variables & Seeds
- **Seeds:** `0, 1, 2` (3 independent decoder training runs per encoder; fixed shared noise bank for evaluation sampling).
- **Dataset:** `torchvision.datasets.OxfordIIITPet` (37 dog & cat breeds, ~7,349 images total with ground-truth pixel segmentation trimaps).
  - Deterministic stratified split: **6,000 train / 1,349 held-out test** (stratified by breed).
  - Images resized/center-cropped to `64×64` for diffusion targets (and `224×224` for frozen ViT-H/14 feature extraction).
  - Paired horizontal flip augmentation during training (features pre-extracted for both original and horizontally flipped images so conditioning matches geometry exactly).
- **Fixed Training Hyperparameters:**
  - Optimizer: `AdamW` (`lr=2e-4`, `weight_decay=1e-4`, betas `(0.9, 0.999)`), linear warmup (500 steps) + cosine decay.
  - Steps: `8,000` optimizer steps, batch size `32` (256,000 image presentations ≈ 42.7 passes over the 6,000 unique training pets; tuned for ~17 min/run on an 8GB RTX 5070 at 2.9 GB peak VRAM), AMP `bf16`, EMA decay `0.999`.
  - Sampling: 50-step Heun/Euler ODE integration from $t=1$ (noise) to $t=0$ (image), generating $K=16$ samples per test image from a fixed shared noise bank at $w = 1.0$ (unguided true conditional distribution).

## 4. Evaluation Metrics
All diffusion metrics are computed strictly on held-out test images (e.g., a fixed stratified subset of 128 test images × $K=16$ samples = 2,048 trajectories per seed) at $w = 1.0$:

1. **Intrinsic Representation Diagnostics (Pre-Diffusion Sanity Check):**
   - **RankMe** (effective rank of standardized embeddings) to check for dimensional collapse.
   - **37-Breed Linear Probe Accuracy** on frozen embeddings.
2. **Step-by-Step Retained Information Curve $R(t)$:**
   At each ODE step $t \in [1 \to 0]$, compute the one-step clean estimate $\hat{x}_0^{(k)}(t) = x_t^{(k)} - t \, v_\psi(x_t^{(k)}, t, c)$ across $K=16$ noise seeds, and normalize cross-sample variance against the unconditional model ($\varnothing$):
   $$R(t)=1-\frac{\mathbb{E}_{n}\!\left[\operatorname{Var}_{k}\left(\hat{x}_{0,n}^{(k)}(t)\mid c\right)\right]}{\mathbb{E}_{n}\!\left[\operatorname{Var}_{k}\left(\hat{x}_{0,n}^{(k)}(t)\mid\varnothing\right)\right]}$$
   ($R=0$: feature carries zero information; $R=1$: feature completely locks down the pixels.)
3. **Frequency-Band Retained Information ($R_{\text{low}}, R_{\text{mid}}, R_{\text{high}}$):**
   Apply 2D FFT radial band-pass decomposition (Low = global shape/layout, Mid = parts like ears/snout, High = fine fur/texture) to $\hat{x}_0^{(k)}(t)$ to track which spatial frequencies lock in at each denoising step and at $t=0$.
4. **Foreground (Pet) vs. Background Retained Information Ratio:**
   Using Oxford-IIIT Pet segmentation trimaps (foreground pet vs. background pixels), compute $R_{\text{fg}}(t)$, $R_{\text{bg}}(t)$, and their ratio $R_{\text{fg}} / R_{\text{bg}}$ to directly test whether I-JEPA locks down "the dog" while discarding background entropy.
5. **Semantic Consistency vs. Pixel Fidelity (at $t=0$):**
   - **Semantic Consistency (Independent Evaluator):** Cosine similarity in frozen **DINOv2-Small** (`facebook/dinov2-small`, never used during training) between generated samples and ground truth ($\text{Sem-GT}$), plus pairwise cosine similarity among the $K=16$ samples ($\text{Sem-Pair}$).
   - **Pixel Fidelity:** Mean **PSNR** and **SSIM** against ground-truth $x_0$.
6. **Visual Grids:** Side-by-side step-by-step denoising trajectories ($t = 0.9, 0.7, 0.5, 0.3, 0.0$) and 8-sample variance heatmaps for held-out dogs & cats (MAE vs. I-JEPA).

## 5. Ablations
1. **Ablation 1 — Encoder Layer Depth (Final Layer 32 vs. Mid-Late Layer 24):**
   Extract features from Layer 24 of both `vit-mae-huge` and `ijepa_vith14_1k` and train matched decoders (1–3 seeds). Tests whether MAE’s pixel-preservation bias is restricted to its reconstruction-facing final layer or is intrinsic to its internal representations.
2. **Ablation 2 — Guidance Scale ($w = 1.0$ vs. $w = 2.0$, Eval-Only):**
   Re-run evaluation sampling with Classifier-Free Guidance $w = 2.0$ (zero extra training) to verify that the I-JEPA vs. MAE variance profile holds for the true conditional distribution ($w=1.0$) and is not a sampling-sharpening artifact.

## Compute Budget
- **Feature extraction (one-time, cached to `data/cache/`):** ~2–3 min per encoder in FP16 (~2.5 GB VRAM; ~150 MB on disk).
- **Decoder training:** ~12–18 min per run on an 8GB RTX GPU or Colab L4 (~20–25 min on T4).
- **Total study:** 6 main runs (2 encoders × 3 seeds) + 2 layer-ablation runs ≈ **1.5–2.5 GPU hours** (~10–15 Colab compute units on L4, or local 8GB GPU).

## Success / Failure Criteria
- **Hypothesis Supported:** Across 3 seeds at $w = 1.0$ (non-overlapping 95% CIs / std error), I-JEPA achieves higher **Semantic Consistency** ($\text{Sem-GT}$, $\text{Sem-Pair}$) and a higher **Foreground-to-Background Retained Information Ratio** ($R_{\text{fg}} / R_{\text{bg}}$), while showing a steeper **low-to-high frequency retention drop** ($R_{\text{low}} - R_{\text{high}}$ larger for I-JEPA than MAE, or higher semantic fidelity per unit of high-frequency/pixel retention).
- **Hypothesis Falsified (Honest Negative Result):**
  1. I-JEPA and MAE produce statistically indistinguishable $R(t)$, frequency, and foreground/background curves (overlapping error bars), OR
  2. One encoder simply dominates uniformly across *all* frequencies, regions, and pixel/semantic metrics (indicating a raw capacity/information-volume gap rather than a selective semantic-vs-pixel filter).

---

## Iteration 2 Addendum — 4×4 Spatial Patch Conditioning (`spatial4`)
- **Motivation from Iteration 1:** Global mean-pooling destroyed spatial pose, yielding painterly blobs (`Sem-GT ≈ 0.16`) and `R_bg > R_fg` (`fg_bg_ratio ≈ 0.75 < 1.0`).
- **Iteration 2 Change (`--cond-mode spatial4`):** Retain the unshuffled `16×16` ViT-H/14 patch grid (passing monotonic `noise = arange(256)` to `ViTMAEModel` and asserting `ids_restore == arange(256)` so MAE tokens are not shuffled), average-pool `16×16 → 4×4` (`[1280, 4, 4]`), standardize per channel across the training split, and condition `ConditionalUNet64` via global AdaGN + zero-initialized **Spatial AdaGN** (`spatial_proj: Conv1x1(1280→256) → SiLU → Conv1x1(256→256)` bilinearly upsampled to each ResBlock's resolution).
- **Runs:** Layer 32 (`mae` & `ijepa`, seeds `0, 1, 2`, `8,000` steps, `batch_size=32`, `amp=bf16`), evaluated at $w=1.0$ and $w=2.0$ (tagged `L32_spatial4_w1` / `L32_spatial4_w2`), keeping all Iteration 1 caches, checkpoints, and results intact.
