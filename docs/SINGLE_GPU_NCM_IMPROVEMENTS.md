# Single-16GB-GPU 1.32B Next-Concept Modeling: Engineering Report & Upstream Contributions

**Technical Report for HazyResearch NCM (`github.com/HazyResearch/ncm`, arXiv:2610.14162)**

---

## 1. Executive Summary & Single-16GB-GPU 1.32B Hardware Profile

This report documents the engineering changes, numerical fixes, memory optimizations, and empirical findings required to run inference, evaluation, and full two-stage training of a **1.32B-parameter Next-Concept Modeling (NCM)** system on a single consumer **16 GB Intel Arc A770 (`xpu:0`)** workstation running **Windows 11 WDDM** and **PyTorch XPU (`torch==2.15.0+xpu`)**.

Every training-time optimization presented here is **quality-neutral**: no gradient approximations beyond standard BF16/Kahan error-compensated updates, no sequence truncation of valid tokens, and no lossy attention approximations are introduced.

### Key Outcomes

- **Upstream Baseline Parity on Consumer XPU:** Verified upstream NCM checkpoints on `xpu:0` (`bfloat16` autocast), achieving **`260.8 ms`** (`batch=1`, `857 MB` VRAM) and **`348.6 ms`** (`batch=16`, `1,265 MB` VRAM, **`13.0x`** speedup over a 24-thread `i7-13700K` CPU) on `tinystories`, and **`53/64` (`82.81%`)** solved in **`10.91s`** (`< 2 GB` VRAM) on `sudoku-hard`.
- **1.32B Training Inside a 14.2 GB WDDM Ceiling:** Trained a structured variable-length text/DSL workload (`1.32B` params = `103.35M` Stage-1 VQ-VAE + `1,217.01M` Stage-2 `NextConceptTransformer`, `7` VQ levels, `256`-token output) without CUDA-only 8-bit optimizers (`bitsandbytes`). A pure-PyTorch **`KahanBF16AdamW`** optimizer, offline `uint16` concept pre-encoding, per-block gradient checkpointing, lossless prefix bucketing, and single-copy checkpointing hold steady training VRAM at **`9,561–9,565 MB`** (**`7,239–7,242 MB`** after `zero_grad`, **`11,588 MB`** peak allocated, **`13,056 MB`** reserved) out of `15,933 MB` physical VRAM.
- **24-Hour Driver Stability & Checkpoint Commit Guard:** Diagnosed and eliminated a `~1.2 GB/hr` Level Zero native handle leak, a deterministic `ze_intel_gpu64.dll` (`0xC0000005` at `0x404ed4`) mid-run `empty_cache()` crash, an XPU `.mean(dim=0)` `NaN` reduction bug, resume-time host commit bloat (`28.5–39.2 GB -> 16.8–20.7 GB`), and checkpoint-serialization commit spikes (`~+9 GB`, `17 -> 26 GB`, resolved by raising `max_commit_growth_gb` headroom from `6.0` to `12.0 GB`).
- **CPU Optimizer Offload A/B Evidence:** Implemented slab-batched CPU offload (`--optimizer-cpu-offload`) + `S`-adaptive activation caching (`--activation-budget-mb`), proving bit-exact step parity (`0.0000` loss/gnorm delta) and `-4,651 MB` steady VRAM reduction (`7,242 -> 2,591 MB`), while showing why GPU-native `KahanBF16AdamW` remains **`3.5x` faster** (`38.40s` vs `139.17s/step`) on `16 GB` GPUs.
- **Wave 1, Wave 2 & Wave 3 Speedups (`74.8 s/step` Day-1 -> `23.78–26.0 s/step`):** Iterative single-variable optimizations—split prefix/target `block_diagonal` SDPA (`-1,962 MB` reserved VRAM, `-16.0%` benchmark / `-26%` live), idle-aware pacing (`-9.4%`), `dropout: 0.0`, compiled strided `QK-Norm + RoPE` via `triton-xpu` (`compile_qk_rope: true`, `-14.5%` to `23.810 s/step` benchmark / `24.68 s/step` live), and 3 static `@triton.jit` `KahanBF16AdamW` kernels (`triton_kahan_adamw: true`, `-2.3%` over W3-A)—cut step latency by **`~3x`** while holding `val_loss` parity.
- **Long-Horizon WDDM Prefix-Bucket Allocator Lesson (`bucket=128` vs `bucket=256`):** Over a short 6-step benchmark, `prefix_bucket_size=128` (`12` shapes) appeared faster (`24.56s`, `11,850 MB` reserved) than `prefix_bucket_size=256` (`26.01s`, `11,900 MB`). However, over `940` live steps, the `12` distinct shapes fragmented the XPU caching allocator up to **`12,924 MB` reserved**, crossing the WDDM spill knee (`27.6–31.9 s/step`). Reverting to **`prefix_bucket_size=256`** (`6` shapes) kept `reserved_mb` steady around **`11.5–12.2 GB`** across **`7,200+` steps**.
- **V2 Tokenizer Dead-Code Fix & 10,000-Step Stage-2 Milestone:** V2 Stage-1 VQ-VAE improvements (`pad_token_id=50257` encoder/pre-quant masking, `restart_relative_frac=0.1`, `50%` structured block mix across `6,408,915` samples, `bs=32x1`, `eos_loss_weight=2.0`, `pad_loss_weight=0.01`) lowered `val_loss` (`2.7682 -> 1.0918`) and **`val_recon`** (`1.7053 -> 0.3306`), achieved **`alive=1.000`** across all 7 codebook levels, `oracle_eos_exact=0.995`, and `oracle_tok_acc=94.87%`. On a structured variable-length text/DSL workload (`1.32B` params, `7` VQ levels, `256`-token output), Stage-2 training has reached **`10,000 / 50,000` steps** with monotonic validation loss descent (`6.8350 -> 3.4928` across 20 consecutive 500-step evals), `L0_acc` rising `2.3% -> 23.4%`, all 7 levels (`L0..L6`) descending cleanly without collapse, and warm A770 BF16 inference at **`~268 ms/item`** (`batch=2`).
- **Upstream PR Cross-Links:** Initial portability and numerical stability PRs are open upstream at [`HazyResearch/ncm#31`](https://github.com/HazyResearch/ncm/pull/31), [`HazyResearch/ncm#32`](https://github.com/HazyResearch/ncm/pull/32), and [`HazyResearch/ncm#33`](https://github.com/HazyResearch/ncm/pull/33), with additional isolated, tested fixes ready to contribute if helpful to maintainers.

### Hardware & Runtime Profile

| Parameter | Verified Specification |
| :--- | :--- |
| **Discrete GPU** | `Intel(R) Arc(TM) A770 Graphics` (`xpu:0`, `15,932.84 MB` physical GDDR6, 512 EUs) |
| **Host OS & Driver** | Windows 11 (`win_amd64`) + WSL2 wrapper, Level Zero `ze_intel_gpu64.dll 1.15.39183.3` |
| **WDDM Safe VRAM Budget** | `~14.2 GB` dedicated allocation ceiling before Windows WDDM shared-memory spill |
| **PyTorch Stack** | Python `3.12.16`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0` |
| **Windows JIT Toolchain** | Visual Studio 2026 Build Tools (`cl.exe 14.52.37025`), loaded via `Import-MsvcBuildEnv` |
| **Stage-1 VQ-VAE** | `103.35M` total / `77.46M` non-embedding (`enc=4, dec=4, dim=512, vocab=4096x7`) |
| **Stage-2 NCP** | `1,217.01M` total / `1,215.95M` non-embedding (`n_layer=24, n_head=32, n_embd=2048`) |
| **Combined Footprint** | **`1,320.36M` (`1.32B`)** parameters; `prefix_len=1536` + `508` concepts (`levels=[4,8,16,32,64,128,256]`) |

### Single-16GB-GPU Training Architecture

```text
+-----------------------------------------------------------------------------+
| Host CPU & Disk (Windows 11 / WSL2, uint16 Memory-Mapped Shards)            |
|  data/memmap/{train_wide,train_curated,eval}/                               |
|   +-- prefix_1536.bin (uint16)  --> _trim_prefix_to_bucket (256..1536)      |
|   +-- gt_idx_508.bin  (uint16)  <-- offline pre-encoded by preencode_concepts|
+-----------------------------------------------------------------------------+
                    | (trimmed prefix_ids, gt_idx[508]) via PCIe
                    v
+-----------------------------------------------------------------------------+
| Intel Arc A770 (xpu:0, 15,933 MB GDDR6 / ~14.2 GB WDDM Safe Ceiling)        |
|                                                                             |
|  1. Frozen Stage-1 VQ-VAE Slices (BF16, 103.35M; encoder/decoder bypassed)  |
|     prefix_ids --> vqvae.encoder.wte ----+                                  |
|     gt_idx     --> vqvae.vq.idx_to_ncm_input + l0_queries                   |
|                                          |                                  |
|                                          v                                  |
|  2. Stage-2 NextConceptTransformer (BF16, 1,217.01M, 24 Blocks)             |
|     * Per-block gradient checkpointing (use_reentrant=False)                |
|     * Static 256-token prefix buckets (6 buckets: 256, 512, ..., 1536)      |
|     * Split block_diagonal SDPA + compiled strided QK-Norm/RoPE (triton-xpu)|
|                                          |                                  |
|                                          v                                  |
|  3. KahanBF16AdamW (In-VRAM, ~8.1 B/param, 3 static @triton.jit kernels)    |
|     * BF16 weights + BF16 kahan_comp + BF16 exp_avg                         |
|     * Factored FP32 exp_avg_sq_row/col (2D) & full FP32 exp_avg_sq (1D)     |
|     * Steady VRAM: 9,561-9,565 MB (7,242 MB post-zero_grad, 11.5-12.2 GB res|
+-----------------------------------------------------------------------------+
                    | (optional --optimizer-cpu-offload for 8-12 GB GPUs)
                    v
+-----------------------------------------------------------------------------+
| Supervisor & Atomic Checkpointing (scripts/run_pipeline.py)                 |
|  * Single-copy _snapshot_to_cpu() -> ncm_latest.pt / weights-only ncm_best  |
|  * save_every=200 + log_every heartbeat + worker recycle (max_commit_growth |
|    12.0 GB headroom for ~+9 GB serialization spikes)                        |
+-----------------------------------------------------------------------------+
```

---

## 2. Zero-Quality-Degradation & Mathematical Equivalence Guarantees

A core design constraint was ensuring every memory or throughput optimization leaves model mathematics unchanged relative to an unoptimized full-sequence BF16/AdamW baseline:

| Optimization | Potential Drift Risk | Equivalence / Guard Mechanism | Verified Result |
| :--- | :--- | :--- | :--- |
| **Offline `gt_idx_508.bin` Pre-Encoding** | Drift if VQ-VAE were updated | Stage-1 VQ-VAE is frozen before Stage-2; `preencode_concepts.py` runs `vqvae.encode()` in eval mode | Bit-identical indices to online `vqvae.encode()` |
| **Factored `KahanBF16AdamW`** | BF16 weight rounding loss | Persistent BF16 `kahan_comp` residual (`p_fp32 = p + kahan_comp`) + FP32 accumulation & vector-norm clip | Clean monotonic convergence (`6.8350 -> 3.4928` val across 10k steps) |
| **Right-Pad Prefix Trimming (`bucket=256`)** | Positional/attention change | Masks only trailing `pad_token_id` columns already zeroed by `prefix_pad_mask`; per-level RoPE preserves `[0..p_eff-1]` and `[0..l_k-1]` | **`0.0`** max logit & loss delta (`test_xpu_core.py`); W3-C `2.35e-6` `val_loss` delta |
| **Boolean 4D SDPA Masks** | Float `-inf` vs bool semantics | `keep_mask = ~torch.isneginf(base_mask)` combined with `~safe_pm` (`all_pad & col0` guard) | Identical SDPA output with lower mask memory |
| **Slab-Batched CPU Offload** | Transfer/shadow drift | Lazy `_cpu_param_shadow` updated in FP32 via identical `_apply_kahan_adamw_update` | **`torch.equal`** bit-exact (`0.0000` delta steps `1..3`) |
| **`S`-Adaptive Activation Caching** | Checkpoint vs eager grads | Caches early blocks `b_idx < cached_blocks` with `fn(x, *args, **kwargs)`; checkpoints remainder | `torch.allclose(..., atol=1e-5, rtol=1e-5)` grad parity |
| **Compiled Strided `QK-Norm + RoPE` (`compile_qk_rope`)** | Inductor fusion drift or checkpoint RNG mutation | RNG-free (`zeros`/`ones`) `warmup_compiled_qk_rope()` before checkpointing preserves `--seed 42`; eager fallback if `cl.exe` missing | `val_loss=7.801806` vs `7.801846` (`4.03e-5` delta), identical `gnorm` |
| **Static `@triton.jit` `KahanBF16AdamW` (`triton_kahan_adamw`)** | Kernel rounding / IGC fast-math drift | 3 static Triton kernels (`_kahan_2d_stats_kernel`, `_kahan_2d_update_kernel`, `_kahan_1d_update_kernel`) with `1e-30` variance floor and eager fallback | `val_loss=8.049546` vs `8.049536` (`1.08e-5` delta), identical `gnorm`, zero NaNs |

---

## 3. Cross-Accelerator Portability (`xpu_compat.py` & Kernel Stability Fixes)

Running `HazyResearch/ncm` cleanly across Intel Arc XPU, NVIDIA CUDA, Apple MPS, and CPU required isolating backend differences in `xpu_compat.py` and fixing several dynamic-shape ops in the model core.

### 3.1 Discrete GPU Filtering & Device Abstraction (`xpu_compat.py`)

Workstations with Intel CPUs (such as `i7-13700K`) expose both an integrated `Intel(R) UHD Graphics 770` and the discrete `Intel(R) Arc(TM) A770 Graphics` through Level Zero. `xpu_compat.py` prevents worker processes from landing on the iGPU:

- **`get_discrete_xpu_indices()` & `select_best_xpu_index()`:** Inspects `torch.xpu.get_device_name(idx)`, selects devices containing `"arc"` and excluding `"uhd"` (falling back to non-UHD devices), and pairs with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` in `run-xpu.sh` / `run-xpu.ps1`.
- **`resolve_device()` & `get_worker_device_ids()`:** Resolves `auto`, `xpu`, `cuda`, `mps`, and `cpu` uniformly across `evaluate.py`, `scripts/eval_shard.py`, `scripts/train_vqvae.py`, `scripts/preencode_concepts.py`, and `scripts/train_ncm.py`.
- **`supports_fp64()`:** Queries `torch.xpu.get_device_capability(dev)` (`has_fp64=0` on consumer Arc silicon) and `mps` availability, keeping statistical accumulators and optimizer math in `float32` instead of `float64`.
- **`autocast_context()`:** Wraps `torch.amp.autocast` with `bfloat16` default (`--dtype float16` triggers a Windows SYCL assertion in mixed-precision attention/VQ paths).
- **`configure_matmul_precision()`:** Applies `torch.set_float32_matmul_precision("high")` on `xpu`/`cuda` and TF32 flags on `cuda`.

### 3.2 Static-Shape `torch.where` Fixes & Attention Fallback (`models/quant.py`, `models/next_concept.py`)

Two classes of PyTorch operations caused runtime errors or excessive compilation on Intel XPU:

1. **Dynamic Boolean Mask Indexing:** PyTorch XPU struggled with dynamic-output boolean indexing (`tensor[mask]`, `nonzero()`). In `models/quant.py`, `kmeans_init_level()` and `_restart_dead_codes()` were rewritten to use fixed-shape `torch.where(mask, ...)` over the full codebook size `V`. Likewise, `_sample_codes()` (`models/quant.py`) and `_sample_level_raw()` (`models/next_concept.py`) replaced `.masked_fill(...)` with `torch.where(..., torch.full_like(..., -torch.inf), ...)`.
2. **FlexAttention Guard (`models/next_concept.py`):** `_should_use_flex_attention()` explicitly returns `False` on `device.type in ("xpu", "mps")`, routing attention cleanly through eager `F.scaled_dot_product_attention` without Triton block-mask compilation failures.
3. **Windows Teardown Exit Guard (`scripts/run_pipeline.py`):** During interpreter shutdown on Windows, PyTorch XPU DLLs can occasionally exit with `0xC0000409` (`3221226505` / `-1073740791`) after Python cleanup finishes. `scripts/run_pipeline.py` calls `shutdown_device_cleanly()` (`gc.collect()`, `synchronize()`, `empty_cache()`, stream flush) inside workers and applies `_coerce_verified_teardown_rc()`, which accepts `0xC0000409` as `rc=0` **only** when `status.json` (`updated_at >= started_at - 1.0`, `state in {"completed", "recycling", "stopped"}`) and required export/checkpoint artifacts (`tokenizer.pt`, `gt_idx_508.bin` + `unigrams.pt`, `generator.pt` / `ncm_latest.pt`) are verified on disk.

---

## 4. Two-Stage Single-GPU Training Pipeline & Single-Copy Atomic Checkpointing

To train a `1.32B` model unattended on a single `16 GB` GPU, `scripts/run_pipeline.py` orchestrates five resumable stages over fixed-width `uint16` memory-mapped binaries (`data/memmap/`):

```text
[1. download] --> [2. shard] --> [3. train_vqvae] --> [4. preencode] --> [5. train_ncm]
                                    25k steps            2.41M rows         WSD + --continuous
                                    1,479 MB VRAM        gt_idx_508.bin     9,569 MB active
```

### 4.1 Stage-1 VQ-VAE (`scripts/train_vqvae.py`)

- **Architecture (`1.32B` Stage-1 config):** `103.35M` total / `77.46M` non-embedding parameters (`in_vocab_size=50304`, `context_length=256`, `compression_factor=1`, `embed_dim=512`, `n_layers=8`, `enc_layers=4`, `dec_layers=4`, `vqvae_vocab_size=[4096]*7`, `levels=[4, 8, 16, 32, 64, 128, 256]`, `pre_quant_groupnorm=8`, `use_qk_norm=true`, `learned_l1_sampling=true`, `learned_l1_cascade=true`, `quant_resi.ratio=0.5`).
- **Initialization:** `_maybe_init_gpt2_wte()` projects GPT-2 `wte` (`768 -> 512`) via centered SVD with norm scaling into `vqvae.encoder.wte[:50257]`, followed by step-0 `kmeans_init_level()` seeding (`kmeans_init_batches=8` in V1, `32` in V2).
- **V1 Baseline Run:** Trained on `4,223,113` blocks (`bs=16 x grad_accum=2`, `lr=3.0e-4 -> 3.0e-5`, `1,501 MB` VRAM, `~8.0s/step`) for `25,000` steps. Final step `25000` achieved `val_loss=2.8836` / `val_recon=1.8188` (best `eval step 24500: val_loss=2.7682 val_recon=1.7181`, overall V1 best `val_recon=1.7053`) with 20-step window active codebook utilization `util=0.266 [0.03,0.04,0.09,0.16,0.30,0.52,0.72]` (where `_reset_codebook_hits()` zeroes `codebook_hit_{i}` every `log_every=20` steps, so `0.72` reflects active codes at L6 within a single 20-step / 640-sequence window rather than global dataset coverage).
- **V2 Tokenizer Improvements (`xpu:0`, 25,000 steps):**
  - **Pad Masking & Pre-Quant Zeroing (`models/vae.py`, `models/vqvae.py`):** Optional `pad_token_id=50257` masking inside VQ-VAE `Encoder` blocks (`key_padding_mask`) combined with pre-quant pad zeroing in `VQVAE._encode_pre_quant()` prevents right-padding tokens from polluting latent codes.
  - **Relative Dead-Code Restart Scaling (`models/quant.py`):** `restart_relative_frac=0.1` scales `_restart_dead_codes()` threshold relative to per-level batch cluster mass `mu_i` (capped at `restart_threshold=1.0`), preventing codebook collapse across all 7 residual levels.
  - **Balanced Structured + Prose Mixture & Weighted CE (`scripts/train_vqvae.py`):** `dsl_mix_ratio=0.50` (`2,188,625` structured blocks alongside `4,220,290` prose blocks = `6,408,915` samples), `bs=32x1`, `eos_loss_weight=2.0`, and `pad_loss_weight=0.01`.
  - **Observed V2 Step `25,000` Results (`1,479 MB` alloc VRAM, `~6.6–6.9s` / 20 steps, `~0.33s/step`):** `val_loss=1.0918` (down from V1 `2.7682`), **`val_recon=0.3306`** (down from V1 best `1.7053`), **`alive=1.000`** (`[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` across all 7 codebook levels on exported `tokenizer.pt`), **`oracle_eos_exact=0.995`**, and **`oracle_tok_acc=94.87%`**.

### 4.2 Offline Concept Pre-Encoding (`scripts/preencode_concepts.py`)

Running `vqvae.encode()` online during Stage-2 training wastes VRAM and compute on every micro-batch. `scripts/preencode_concepts.py` runs the frozen `tokenizer.pt` once across all Stage-2 shards (`xpu:0`, `bfloat16`, `batch_size=256`), producing:

- **V1 `gt_idx_508.bin` (`uint16` memmap across `[4, 8, 16, 32, 64, 128, 256]` = `508` indices/row):** `3,016,205` total targets (`train_wide: 2,190,985`, `train_curated: 822,140`, `eval: 3,080`).
- **V2 Balanced Shards & Pre-Encoding (`data/memmap/`):** Excluding `"eval"` from `unigrams.pt` frequency accumulation, `preencode_concepts.py` encoded **`2,412,081`** rows into `gt_idx_508.bin`: `train_wide` (`2,188,625` rows, `3219.21s`), `train_curated` (`218,016` rows, `321.07s`), and `eval` (`5,440` rows, `8.52s`). Rebalancing the curated multi-mode shard dropped dominant mode skew from **`98.55%` -> `39.01%`** (`0.3901`) while expanding minority-mode representation across both training (`698 -> 28,303` minority-mode rows, `40.5x`) and held-out evaluation (`0 -> 812` rows).
- `unigrams.pt` (`token_unigram` and `level0_unigram` frequency distributions, computed from training shards only in V2) used for inference penalty calibration.
- During Stage-2 (`_forward_ncm_step`), the VQ-VAE decoder and encoder transformer blocks are never invoked: only `vqvae.encoder.wte(prefix_ids)` and `vqvae.vq.idx_to_ncm_input(gt_idx)` execute.

### 4.3 Single-Copy Atomic Checkpointing & Resume Hygiene (`scripts/train_ncm.py`)

Saving a `1.22B` model + optimizer state (`ncm_latest.pt`, `ncm_best.pt`, `export/generator.pt`) naively creates redundant CPU copies of `state_dict()` and spikes host RAM commit:

- **Single-Copy CPU Snapshots (`_snapshot_to_cpu`, `_get_model_cpu_sd`, `_get_opt_cpu_sd`):** At any save/eval/export/recycle step, `net.state_dict()` and `optimizer.state_dict()` are snapshotted to CPU at most once and reused across `best_ckpt`, `export_gen_path`, and `latest_ckpt`, then explicitly cleared (`model_cpu_sd = None; opt_cpu_sd = None; gc.collect()`). As of Stage 14, `save_every` is tightened from `500` to **`200`**, `ncm_best.pt` is written **weights-only** (omitting `"optimizer"` while `ncm_latest.pt` keeps full resumable optimizer state), and `status.json` receives `log_every` `"state": "running"` heartbeats.
- **Atomic File Writes:** `_atomic_save()` and `_atomic_write_json()` write to `<name>.tmp` followed by `os.replace()` so `STOP` or power-loss interruptions never corrupt `ncm_latest.pt`, `status.json`, or `pipeline_state.json`.
- **Resume Memory Release:** Explicitly deleting the VQ-VAE checkpoint dictionary (`del tok_sd`) and Stage-2 resume checkpoint (`del ckpt; gc.collect()`) immediately after `load_state_dict()` dropped steady host RAM commit from `28.5–39.2 GB` down to `16.8–20.7 GB`.

---

## 5. Factored `KahanBF16AdamW` Optimizer & Intel XPU `.mean(dim=0)` `NaN` Fix

### 5.1 Memory Breakdown: Why Standard AdamW Fails on 16 GB

For the **`1,217.01M`**-parameter Stage-2 `NextConceptTransformer`, standard mixed-precision `AdamW` requires FP32 master weights (`4 B`), FP32 first moments (`4 B`), FP32 second moments (`4 B`), BF16 weights (`2 B`), and BF16 gradients (`2 B`) — **`16–18 B/param` (`> 19.5 GB`)**, exceeding the `~14.2 GB` WDDM ceiling before activations. Meanwhile, `bitsandbytes` 8-bit optimizers are CUDA-specific and unavailable on Intel XPU.

Implemented in pure PyTorch (`scripts/train_ncm.py`), **`KahanBF16AdamW`** cuts steady parameter + optimizer + gradient footprint to **`~8.1 B/param`**:

| Tensor Group | Storage Dtype | Bytes / Param | Update Semantics |
| :--- | :--- | :---: | :--- |
| **Trainable Weights (`p`)** | `bfloat16` | `2.0 B` | Updated in-place from FP32 Kahan accumulator |
| **Kahan Residual (`kahan_comp`)** | `bfloat16` | `2.0 B` | Captures `p_fp32 - p_bf16` truncation error every step |
| **First Moment (`exp_avg`)** | `bfloat16` | `2.0 B` | Unpacked to `float32` for `beta1=0.9` momentum |
| **Second Moment (2D weights)** | `float32` (`row`, `col`) | `< 0.1 B` | Adafactor rank-1 row/col means (`beta2=0.95`, bias-corrected) |
| **Second Moment (1D norms/biases)** | `float32` (`exp_avg_sq`) | `4.0 B` (tiny share) | Full FP32 second moment for non-2D tensors |
| **Gradients (`p.grad`)** | `bfloat16` | `2.0 B` | Freed immediately via `zero_grad(set_to_none=True)` |

**Measured `xpu:0` VRAM (1.32B Stage-2 Run):**
- **After `optimizer.zero_grad(set_to_none=True)`:** `7,239–7,242 MB` allocated (`7238.92 MB`).
- **Steady Training (gradients live):** `9,561–9,565 MB` allocated.
- **Peak Allocated (`max_memory_allocated`):** `11,588 MB` (`11588.26 MB`).
- **Reserved Pool:** `13,056 MB` initial unsplit / `11,500–12,200 MB` steady after split SDPA (`bucket=256`) out of `15,933 MB` physical (zero WDDM shared-memory spill).

### 5.2 Intel XPU `.mean(dim=0)` `NaN` Root Cause & Fix

During initial 1.32B Stage-2 bring-up, step `1` logged `loss=7.8600`, and by step `20` training collapsed to `loss=nan`. Investigation isolated an Intel XPU reduction bug when computing `.mean(dim=0)` / `.mean(dim=1)` on squared FP32 gradient tensors inside `KahanBF16AdamW`, corrupting `exp_avg_sq_col` / `exp_avg_sq_row` with `NaN`s on the first optimizer step.

The fix in `_apply_kahan_adamw_update()` and `_clip_grad_norm_fp32()` (`scripts/train_ncm.py`) enforces:

1. **Explicit Sum-Div Reductions:** Replaced `g_sq.mean(dim=1)` and `g_sq.mean(dim=0)` with `(g_sq.sum(dim=1) / float(g_sq.shape[1])).clamp_min(0.0)` and `(g_sq.sum(dim=0) / float(g_sq.shape[0])).clamp_min(0.0)`, plus `(r_hat.sum() / float(r_hat.numel())).clamp(min=1e-30)`.
2. **Non-Negativity Clamping:** Clamps `r_hat`, `c_hat`, and `v_hat` with `.clamp_min(0.0)` prior to `v_hat.sqrt()` so numerical noise never yields negative square roots.
3. **FP32 Vector-Norm Gradient Clipping:** `_clip_grad_norm_fp32()` accumulates `torch.linalg.vector_norm(g.detach().float())` in `float32`, verifies `torch.isfinite(total_norm)`, and skips `optimizer.step()` on non-finite loss or gradient norms.

Immediately after applying this fix, Stage-2 training resumed cleanly with finite gradients (`step 1: loss=7.8600 gnorm=0.327` -> `step 20: loss=7.7426 gnorm=0.223` -> `step 1540: loss=4.6826`).

---

## 6. Lossless Right-Pad Prefix Trimming, Boolean 4D Masks & Static Bucketing

With `use_flex_attention: false` on XPU, `F.scaled_dot_product_attention` runs the `O(S^2)` math path over `S = prefix_len + 508`. At full `prefix_len=1536`, `S = 2,044` even when most real input prompts occupy `100–600` tokens followed by right-padding (`prefix_pad_token_id=50257`).

### 6.1 Why Dynamic Trimming & Static Bucketing Are Lossless

1. **CPU-Side Bucket Trimming (`_trim_prefix_to_bucket`, `scripts/train_ncm.py`):** Before moving `prefix_ids` to GPU, the trainer finds the rightmost non-pad token across the micro-batch and rounds up to a multiple of `prefix_bucket_size` (`256` -> **`6` static buckets** `{256, 512, 768, 1024, 1280, 1536}`). Static bucketing avoids XPU/SYCL kernel recompilation churn across arbitrary lengths while cutting average `S^2` attention FLOPs and activation memory dramatically. (As detailed in Section 12.3, testing `128`-token / 12-bucket granularity looked faster over 6 steps but caused long-horizon WDDM allocator fragmentation over 940 steps, making `256` the verified long-run optimum.)
2. **Sliced Per-Level RoPE & Masks (`models/next_concept.py`):**
   - Per-level RoPE indexes prefix positions `[0..p_eff-1]` independently of target level chunks `[0..l_k-1]`. Slicing `(self.rope_cos[:p_eff], self.rope_cos[p_full:])` preserves every token's exact rotary embedding.
   - `attn_mask_for_masking` is sliced at `p_eff` (`[:p_eff, :p_eff]`, `[:p_eff, p_full:]`, `[p_full:, :p_eff]`, `[p_full:, p_full:]`).
   - `_level0_slice()` takes `p_eff=p_eff` so `predict_level0` indexing remains exact.
   - Because trailing positions `[p_eff..p_full-1]` were `pad_token_id`, `prefix_pad_mask` already masked their keys to `-inf` (zero attention weight), making trimming **mathematically lossless (`0.0` logit difference)**.
3. **Boolean 4D SDPA Masks (`models/next_concept.py`):** Replaced float `-inf` additive attention masks with `keep_mask = ~torch.isneginf(base_mask)` intersected with `key_keep` (`~safe_pm`, keeping `col0` unmasked if an entire row is pad to avoid `softmax(-inf)` `NaN`s). Boolean masks cut mask memory and avoid per-layer `dtype` casts.

---

## 7. Windows WDDM / Level Zero Driver Findings, Checkpoint Commit Spike & Worker Recycling

Extended multi-hour and multi-day runs on Windows 11 WDDM (`ze_intel_gpu64.dll 1.15.39183.3`) uncovered four distinct driver/memory failure modes that do not appear in short unit tests.

### 7.1 Finding 1: `~1.2 GB/hr` Native Handle Leak from Per-Step `empty_cache()`

Calling `torch.xpu.empty_cache()` (`zeMemFree` / `zeMemAllocDevice`) every step or micro-batch caused native Level Zero / WDDM driver memory to grow monotonically over a ~22-hour run, eventually bloating to **`14.45 GB` Dedicated VRAM + `7.27 GB` Shared WDDM spill**, **`39.22 GB` host commit**, and collapsing step latency to **`98.0s/step`**.

### 7.2 Finding 2: Deterministic `ze_intel_gpu64.dll` `0xC0000005` Crash at Offset `0x404ed4`

To bound reserved VRAM below the `14.2 GB` ceiling, an intermediate build introduced `configure_vram_cap(..., xpu_memory_fraction=0.86)` and `trim_vram_cache_if_needed(..., max_reserved_vram_mb=12400)` (`xpu_compat.py`). On `--seed 42`, PyTorch's steady reserved pool was **`13,056 MB`**, so setting `max_reserved_vram_mb=12400 < 13,056` triggered `torch.xpu.empty_cache()` immediately after freeing `~2.3 GB` of gradients at steps `1` and `3`. On **two consecutive runs**, `ze_intel_gpu64.dll` (`1.15.39183.3`) crashed deterministically with an access violation (`0xC0000005`) at offset **`0x404ed4`** mid-step `4`.

Disabling mid-run cache trimming and hard fraction caps via **`--max-reserved-vram-mb 0 --xpu-memory-fraction 0`** completely eliminated the `0x404ed4` crash across full multi-step runs.

### 7.3 Finding 3: Windows Checkpoint Serialization Commit Spike (`~+9 GB`)

During unattended training, periodic full-state checkpoint serialization (`ncm_latest.pt`) temporarily bumps Windows process commit (`PrivateUsage`) by **`~+9 GB`** (for example, **`17 GB -> 26 GB`**) while building and writing CPU state snapshots. When the commit-growth recycle guard `max_commit_growth_gb` was initially set tightly at **`6.0 GB`**, a routine checkpoint save triggered a false-positive worker recycle even though host memory dropped right back once `gc.collect()` released the snapshot. Raising **`max_commit_growth_gb` headroom to `12.0 GB`** (relative to the settled minimum commit across steps `3..15` since resume) prevents false-positive recycles across checkpoint boundaries while still catching genuine multi-gigabyte driver leaks.

### 7.4 Finding 4: Desktop Responsiveness & Supervisor Worker Recycling

To support unattended multi-day runs while keeping the Windows desktop interactive and preventing residual driver commit growth:

- **Win64-Safe Priority Lowering (`xpu_compat.py`):** `lower_process_priority_for_desktop()` sets `BELOW_NORMAL_PRIORITY_CLASS` (`0x00004000`) using explicit `ctypes.c_void_p` `HANDLE` `argtypes`/`restype` (fixing 64-bit pointer truncation under default `c_int`), paired with `desktop_yield_ms: 15` between micro-steps when the desktop is active.
- **Process Commit Telemetry (`xpu_compat.py`):** `get_process_commit_gb()` queries `K32GetProcessMemoryInfo` (`PrivateUsage` / `PagefileUsage`) via `ctypes`.
- **Clean Worker Recycling (`scripts/train_ncm.py`, `scripts/run_pipeline.py`):** When `NCM_PIPELINE_LOG_ACTIVE=1` (or `--allow-recycle-exit`), `train_ncm.py` triggers a clean checkpointed exit (`status.json` `state="recycling"`) on any of:
  1. `recycle_every: 500` steps (`steps_since_start >= 500`),
  2. `max_commit_growth_gb: 12.0` above `baseline_commit_gb` (the settled minimum commit across steps `3..15` since resume, giving headroom above the `~+9 GB` checkpoint serialization spike), or
  3. `max_process_commit_gb: 45.0` absolute commit ceiling.
- `run_pipeline.py` detects `state == "recycling"` (verifying `ncm_latest.pt` exists and coercing any Windows `0xC0000409` DLL teardown code), pauses `2.0s`, and respawns `train_ncm.py --resume` with a fresh Level Zero context.

---

## 8. Hybrid CPU-RAM Optimizer Offload + `S`-Adaptive Activation Caching (`xpu:0` A/B Benchmark)

To test whether freeing additional VRAM on consumer GPUs allows un-checkpointing early transformer blocks for higher throughput—or enables `1.32B` training on tighter `8–12 GB` cards—we implemented and benchmarked **slab-batched CPU optimizer offload** (`--optimizer-cpu-offload`) paired with **sequence-length-adaptive activation caching** (`--activation-budget-mb`).

### 8.1 Design (`scripts/train_ncm.py`)

1. **Slab-Batched `KahanBF16AdamW(cpu_offload=True)`:**
   - Stores `kahan_comp`, `exp_avg`, and `exp_avg_sq_row`/`col`/`exp_avg_sq` in CPU RAM.
   - Maintains lazy `bfloat16` CPU weight shadows (`_cpu_param_shadow`) outside `state_dict()` — **zero checkpoint schema change**, supporting compatible cross-resume (`GPU -> CPU-offload -> GPU`) via `sync_cpu_shadows()`, and **zero GPU-to-CPU weight readbacks** after step `1`.
   - Packs gradients and updated weights into contiguous **`SLAB_MAX_ELEMS = 64 * 1024 * 1024`** (`128 MB` BF16) slabs for coarse-grained PCIe DMA transfers instead of hundreds of per-parameter copies.
2. **`S`-Adaptive Gradient Checkpointing (`_enable_gradient_checkpointing`):**
   - At each block forward, estimates activation memory as `est_block_mb = B * (n_head * S^2 * 4.2 + S * n_embd * 36.0) / 1024^2`.
   - Leaves the first `cached_blocks = min(total_blocks, int(activation_budget_mb // est_block_mb))` blocks un-checkpointed; shorter `256`/`512`-token buckets cache more blocks, while `1536`-token buckets automatically checkpoint more blocks to stay within budget.

### 8.2 Verification & Live `xpu:0` `--seed 42` A/B Benchmark

- **Unit & Cross-Resume Parity (`tests/test_xpu_core.py`, `tests/test_xpu_training.py`):** `84/84` tests passed in `76.12s`, verifying `torch.equal` bit-exactness across multi-slab CPU offload (`SLAB_MAX_ELEMS=32`), cross-resume `GPU -> CPU-offload -> GPU`, and `S`-adaptive gradient parity (`torch.allclose(..., atol=1e-5, rtol=1e-5)`).
- **Live `xpu:0` A/B Run (`1.32B` Stage-2, `--seed 42`, `--max-reserved-vram-mb 0 --xpu-memory-fraction 0`):**

| Configuration | Steps | Loss (`1..3`) | Grad Norm (`1..3`) | Steady VRAM (`post-zero_grad`) | Peak Alloc / Reserved | Host Commit | Step Time (`mean`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **Pure-GPU `KahanBF16AdamW`** (`cpu_offload=False`, `act_budget=0`) | `1..3` | `7.8603 / 7.8514 / 7.8657` | `0.327 / 0.306 / 0.304` | **`7,242 MB`** (`9,563 MB` active) | `11,588 MB` / `13,056 MB` | **`15.3–17.6 GB`** | `33.62s / 44.50s / 37.07s` (**`38.40s/step`**; `40.0–43.3s` prod) |
| **Hybrid CPU-Offload + Cache** (`cpu_offload=True`, `act_budget=2800`) | `1..6` | `7.8603 / 7.8514 / 7.8657` (`0.0000` delta) | `0.327 / 0.306 / 0.304` (`0.000` delta) | **`2,591 MB`** (`-4,651 MB`!) | `12,405 MB` / `22,076 MB` | `38.9–40.1 GB` | `118.55s / 166.66s / 117.22s / 134.58s / 129.27s / 148.14s` (**`139.17s/step`** steps `2..6`, **`3.5x` slower**) |

### 8.3 Engineering Conclusion

- **Keep CPU offload OFF on `16 GB` GPUs:** GPU-native `KahanBF16AdamW` already fits comfortably inside `16 GB` (`9.56 GB` steady / `11.59 GB` peak). Offloading `~4.7 GB` of optimizer states plus `~2.4 GB` of BF16 weight shadows pushed host commit to `38.9–40.1 GB`, introducing host RAM paging pressure and 128-block PCIe/DDR round-trip overhead (`139.17s/step`) that far outweighed saved activation recompute time.
- **Use `--optimizer-cpu-offload` as an enabling mode for `8–12 GB` GPUs:** Dropping steady weight+optimizer VRAM from `7,242 MB` to `2,591 MB` (`-4,651 MB`) makes `1.32B` fine-tuning or Stage-2 training feasible on smaller cards when `act_budget=0` is used.

---

## 9. Empirical `1.32B` Convergence, File Map & Upstream PR Status

### 9.1 Stage-2 Convergence: Early Bring-Up & 10,000-Step Milestone (`1.32B` Structured Text/DSL Workload)

On a structured variable-length text/DSL workload (`1.32B` parameters, `7` VQ levels, `256`-token output), Stage-2 training has progressed cleanly from initial bring-up through **`10,000 / 50,000` steps** on a single Intel Arc A770 (`xpu:0`, `bfloat16`):

- **Early Bring-Up Trajectory (V1 Shard, `steps 1 -> 1,574`):**

| Step | Phase / Dataset Partition | `lr` | `train_loss` | `gnorm` | `val_loss` | `L0_acc` | Per-Mode `val_loss` (`Mode A` / `Mode B`) | Host Commit | Step Cadence |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `warmup` (`wide`) | `1.50e-07` | `7.8600` | `0.327` | — | — | — | — | `31.87s` |
| `500` | `warmup` (`wide`) | `7.50e-05` | `6.1331` | `0.727` | **`6.2278`** | **`0.055`** (`5.5%`) | `6.3591` / `5.9772` | — | — |
| `1,000` | `warmup -> stable` | `1.50e-04` | `5.2385` | `0.498` | **`5.5915`** | **`0.273`** (`27.3%`) | `5.7130` / `5.3594` | — | — |
| `1,500` | `stable` (`wide`) | `1.50e-04` | `4.9880` | `0.427` | **`5.2075`** | **`0.695`** (`69.5%`) | `5.3032` / `5.0249` | — | — |
| `1,525` | `stable` (post-recycle) | `1.50e-04` | `4.8823` | `0.425` | — | — | — | `24.8 GB` | `40.04s` |
| `1,540` | `stable` (`wide`) | `1.50e-04` | **`4.6826`** | `0.553` | — | — | — | `20.7 GB` | `43.31s/step` (`649.66s` / 15) |
| `1,560` | `stable` (`wide`) | `1.50e-04` | `4.9307` | `0.450` | — | — | — | `16.8 GB` | `46.15s/step` (`922.96s` / 20) |
| `1,574` | `stopped` (clean `STOP`) | `1.50e-04` | `4.9055` | — | — | — | best `5.2075` | — | `7,239 MB` post-`zero_grad`, `11,588 MB` peak |

- **V2 Stage-2 Milestone (`steps 0 -> 10,000 / 50,000`, `level_loss_weight_power=0.5`, `prefix_bucket_size=256`):**
  - **Monotonic Validation Loss Descent:** **`6.8350 -> 3.4928`** across **20 consecutive 500-step evaluations** (`step 500` through `step 10,000`) with zero regressions.
  - **Coarse Level-0 Accuracy:** `L0_acc` climbed steadily from **`2.3%` -> `23.4%`** on the expanded V2 7-level balanced evaluation benchmark.
  - **All 7 Hierarchy Levels (`L0..L6`) Healthy:** Every residual level from coarse (`L0`, 4 concepts) to fine (`L6`, 256 concepts) descended cleanly without level collapse or gradient instability.
  - **Steady WDDM Memory & Inference Throughput:** With `prefix_bucket_size=256` restored, reserved VRAM remained steady at **`11.5–12.2 GB`** across **`7,200+` continuous steps**, and warm Intel Arc A770 `bfloat16` inference achieved **`~268 ms/item`** (`batch=2`).

### 9.2 Core File Map

| File | Role in Single-GPU / XPU Stack |
| :--- | :--- |
| `xpu_compat.py` | Discrete XPU selection, `autocast_context`, `supports_fp64`, Win64 commit & priority helpers |
| `models/common.py` | Device-agnostic attention, RMSNorm/LayerNorm, RoPE, compiled strided `QK-Norm + RoPE` (`compile_qk_rope`), and block primitives |
| `models/next_concept.py` | FlexAttention XPU/MPS guard, static `torch.where` sampling, `p_eff` slicing, boolean 4D SDPA masks, KV-cached prefix-trimmed `generate()` |
| `models/quant.py` | Static `torch.where` K-means & dead-code restart fixes for XPU + `restart_relative_frac` mass scaling |
| `models/vae.py`, `models/vqvae.py` | Stage-1 VQ-VAE `Encoder` `pad_token_id` masking (`key_padding_mask`) and `_encode_pre_quant` pad zeroing |
| `scripts/train_vqvae.py` | Resumable Stage-1 VQ-VAE trainer (`dsl_mix_ratio=0.50`, `eos_loss_weight=2.0`, `pad_loss_weight=0.01`, GPT-2 SVD `wte` init, step-0 K-means seeding) |
| `scripts/preencode_concepts.py` | Offline `uint16` `gt_idx_508.bin` + `unigrams.pt` generator (excludes `"eval"` partition from unigrams in V2) |
| `scripts/train_ncm.py` | `KahanBF16AdamW` (eager + 3 static `@triton.jit` kernels via `--triton-kahan-adamw`), `.mean(dim=0)` `NaN` fix, `256`-bucket trimming, `level_loss_weight_power`, `warmup_compiled_qk_rope`, single-copy saves (`ncm_best.pt` weights-only), `log_every` heartbeat, settled commit recycle (`max_commit_growth_gb=12.0`), CPU offload, `_ModeBalancedSampler` |
| `scripts/run_pipeline.py` | 5-stage supervisor with `0xC0000409` teardown coercion and worker auto-respawn |
| `run-train-xpu.ps1` | Windows XPU training wrapper loading VS 2026 Build Tools via `Import-MsvcBuildEnv` for `triton-xpu` |
| `tests/test_xpu_core.py`, `tests/test_xpu_training.py`, `tests/test_cli_orchestration.py` | Parity, prefix-trim equivalence, V2 VQ-VAE/sharding, Wave-3 Triton/bucket, recycle guard, CPU-offload cross-resume, and CLI tests (`242 passed` CPU/non-XPU + `25 passed` CLI = **`267 passed`** without active GPU; **`172 passed`** across `test_xpu_core.py` + `test_xpu_training.py`) |

### 9.3 Open Upstream PRs & Additional Tested Contributions (`HazyResearch/ncm`)

- **Currently Open Upstream PRs:**
  - [`HazyResearch/ncm#31`](https://github.com/HazyResearch/ncm/pull/31)
  - [`HazyResearch/ncm#32`](https://github.com/HazyResearch/ncm/pull/32)
  - [`HazyResearch/ncm#33`](https://github.com/HazyResearch/ncm/pull/33)
- **Additional Isolated, Tested Fixes Available to Upstream (if helpful):**
  1. **`_TiedCodebookHead` FP32/BF16 precision** alignment to prevent mixed-precision dtype mismatches in tied codebook projection paths.
  2. **VQ-VAE pad isolation + relative restart scaling** (`models/vae.py`, `models/vqvae.py`, `models/quant.py`: optional `pad_token_id` encoder masking, pre-quant pad zeroing, and `restart_relative_frac` batch-mass scaling eliminating dead codes across all 7 levels).
  3. **Split prefix (`P x P`) + target (`T x (P + T)`) `block_diagonal` SDPA** (`models/common.py`, `models/next_concept.py`: `-1,962 MB` reserved VRAM and `-16%` to `-26%` training step speedup).
  4. **Lossless right-pad prefix trimming** (`_trim_prefix_to_bucket`, `p_eff` RoPE/mask slicing, boolean 4D SDPA masks, and `query_level0=True` KV-cached prefix-trimmed `generate()` delivering `5.56x` A770 BF16 and `11.04x` CPU FP32 inference speedups with exact parity).
  5. **`SelfAttention` QK-norm BF16 SDPA alignment** and compiled strided `QK-Norm + RoPE` with RNG-free pre-warmup (`models/common.py`).
  6. **`level_pos_embed` and CLI orchestration fixes** along with pure-PyTorch `KahanBF16AdamW` (eager + 3 static `@triton.jit` kernels) for single-`16 GB`-GPU training.

---

## 10. Iterative Single-Variable Optimization Scorecard (1.32B on Intel Arc A770)

Following initial `1.32B` stabilization, six single-variable training and inference optimizations were evaluated sequentially on `xpu:0` (`--seed 42`) with strict numerical-parity gates and automatic rollback on regression:

| Stage | Optimization | Status | Empirical `xpu:0` / CPU Outcome |
| :---: | :--- | :---: | :--- |
| **1** | **Split Prefix (`P x P`) + Target (`T x (P + T)`) `block_diagonal` SDPA** (`models/common.py`, `models/next_concept.py`) | **PROMOTED** | Benchmark `45.14s -> 37.90s/step` (`-16.0%`), `-1,962 MB` reserved VRAM (`13,912 -> 11,950 MB`), `val_loss=7.7399` parity; live run `~44.3s -> 32.0–32.8s/step` (`-26%`) |
| **2** | **Finer Static Prefix Buckets (`256 -> 64`)** | **ROLLED BACK** | `38.06s/step` vs `37.90s/step` Stage-1 baseline (`+0.16s` slower), step-4 allocator spike (`47.54s`), `+536 MB` reserved VRAM (`11,950 -> 12,486 MB`) from XPU block fragmentation across 24 buckets |
| **3** | **Idle-Aware Win32 Desktop Pacing (`GetLastInputInfo`, `desktop_idle_sec=60.0`)** (`xpu_compat.py`, `scripts/train_ncm.py`) | **PROMOTED** | Zeroes `15 ms` micro-step compositor yields when desktop is idle (`>= 60 s`), cutting idle step time `37.90s -> 34.34s/step` (`-9.4%`, `31.4–31.7s` warm) with `val_loss=7.739908` parity |
| **4** | **Stratified Multi-Mode Validation (`_build_stratified_eval_subset`, `eval_batches=96`)** (`scripts/train_ncm.py`) | **PROMOTED** | Round-robin balances `96` samples across all `3` task modes present in the `3,080`-row validation shard (`32 + 32 + 32`) in `14.30s` (`2,591 MB` alloc), eliminating blind spots of unstratified `32`-row slicing |
| **5** | **Persistent CPU FP32 EMA Shadow Export (`ema_decay=0.999`, `ema_every=20`)** | **ROLLED BACK** | Regressed `37.90s -> 38.25s/step` (`+0.35s`, steps `5–6` `43.47s / 42.89s`), added `+7.0 GB` host virtual commit (`17.1 -> 24.2 GB`) and `+2.3 GB` per checkpoint (`9.1 GB`); WSD decay averaging can run offline at zero runtime cost |
| **6** | **KV-Cached + Right-Pad-Trimmed `generate()` for `query_level0=True` (`not l0_ar`)** (`models/next_concept.py`) | **PROMOTED** | Prefills right-trimmed `p_eff` prefix once with `_pbias` + `[P - p_eff : P + L_cur]` RoPE alignment: **`11.04x` faster on CPU FP32** (`40,975.3 -> 3,710.7 ms/item`, **`1016/1016` `torch.equal` parity**) and **`5.56x` faster on `xpu:0` BF16** (`1,219.2 -> 219.4 ms/item`, 10-prompt `query_level0` benchmark batch at `batch_size=2`) |

### 10.1 Sustained Production Throughput & Why `11x` CPU Inference Does Not Rehabilitate Training CPU Offload (`16 GB`)

- **Sustained Live `180`-Step Production Telemetry (`steps 2,600 -> 2,780`):** Combining Stage 1 split SDPA, Stage 3 idle-aware `60s` desktop pacing, and Stage 4 `96`-sample stratified validation reduced unattended `xpu:0` production step latency from `~44.3s/step` down to **`30.90s/step` mean (`5,562.15s` over `180` steps; `29.87–31.43s/step` per 20-step window, `-30.2%`)** at steady **`9,565 MB`** allocated VRAM and **`16.7–17.5 GB`** Windows commit (`train_loss` reaching **`4.19–4.27`**).
- **Decoupled CPU Paths (`generate()` vs `--optimizer-cpu-offload`):** Stage 6's **`11.04x`** CPU speedup (`40,975.3 -> 3,710.7 ms/item`) makes zero-VRAM `--device cpu` evaluation practical alongside active GPU training (`~3.7s/prompt` with `0 MB` GPU contention), but it **does not** make `--optimizer-cpu-offload` viable for training speedup on `16 GB` GPUs:
  1. **Parallel vs Sequential Execution:** `_forward_ncm_step()` teacher-forces all `508` target concepts in a single parallel pass (already optimized by Stage 1 split attention) and never invokes `generate()` KV caching.
  2. **PCIe + Windows Commit Bottleneck:** Offloading optimizer state moves `~4.86 GB/step` (`2.43 GB` gradients GPU->CPU + `2.43 GB` weights CPU->GPU) per step and pushes host commit to **`38.9–40.1 GB`** (`139.17s/step` due to host paging), whereas un-checkpointing ~8–12 early blocks recovers at most **`~2.5–4s/step`**. Stage 5 confirmed the same host-memory sensitivity when adding only a `+4.87 GB` FP32 CPU shadow spiked commit to `24.2 GB` and regressed step time. `--optimizer-cpu-offload` therefore remains an enabling mode exclusively for `8–12 GB` cards where in-VRAM `KahanBF16AdamW` does not fit.

---

## 11. Wave-2 Optimization (`triton-xpu` Unlock, Kernel Probes & Stage 14 Ops Hardening)

Following Wave 1 (`30.90 s/step` live) and setting `dropout: 0.0` for the Wave-2 Stage 10 baseline (`26.8–29.0 s/step` live; `27.860 s/step` `mean(3..6)` 6-step benchmark), Wave 2 unlocked native Windows `torch.compile` / `triton-xpu==3.9.0` execution, isolated kernel-level wins from compiler pitfalls, and hardened unattended checkpointing and multi-mode sampling.

### 11.1 End-to-End `xpu:0` Step Latency Trajectory (`1.32B` Stage-2 Training)

| Milestone | Configuration / Change | Live `xpu:0` Cadence | 6-Step `xpu:0` Gate (`mean(3..6)`) |
| :--- | :--- | :---: | :---: |
| **Day-1 Unbucketed** | Initial `1.32B` Stage-2 bring-up (`S=2,044`) | `74.4–75.2 s/step` | — |
| **Initial Bucketed** | `256`-token right-pad buckets + boolean 4D SDPA masks | `40.8–52.6 s/step` | `38.40 s/step` (steps `1..3`) |
| **Wave 1 (Stages 1 + 3 + 4)** | Split SDPA + idle-aware Win32 pacing + stratified eval | **`30.90 s/step`** | `34.34 s/step` (Stage 3 idle) |
| **Wave-2 Baseline (Stage 10)** | `dropout: 0.0` baseline anchor | **`26.8–29.0 s/step`** | **`27.860 s/step`** (`mean(2..6)=29.824 s`, warm `5..6=25.68–26.27 s`) |
| **Wave-2 Stage 13d** | `compile_qk_rope: true` (fused strided `QK-Norm + RoPE`) | **`24.68 s/step`** | **`23.810 s/step`** (`mean(2..6)=25.774 s`, warm `5..6=21.95 s`, **`-14.5%`**) |
| **Wave-3 W3-A (V2 Baseline)** | V2 shards + `level_loss_weight_power: 0.5`, `prefix_bucket_size: 256`, `triton_kahan_adamw: false` | — | `26.625 s/step` (`mean(2..6)=27.112 s`, warm `5..6=26.69 s`) |
| **Wave-3 W3-B (`--triton-kahan-adamw`)** | 3 static `@triton.jit` `KahanBF16AdamW` kernels (`triton_kahan_adamw: true`, `bucket=256`) | **Steady `11.5–12.2 GB` res across `7,200+` steps** | `26.005 s/step` (`mean(2..6)=26.056 s`, warm `5..6=25.86 s`, **`-2.3%`** vs W3-A) |
| **Wave-3 W3-C (`bucket=128`, later reverted)** | W3-B + `prefix_bucket_size: 128` (`12` static buckets) | `23.78 s/step` (`steps 2..20`), degraded to `27.6–31.9 s/step` at `940` steps (`12,924 MB` res) | `24.558 s/step` (`mean(2..6)=24.444 s`, warm `5..6=24.44 s`, **`-7.8%`** vs W3-A) |

### 11.2 Wave-2 Probes, Kernel Compilations & Stage 14 Scorecard

| Stage / Probe | Optimization / Experiment | Status | Empirical `xpu:0` / Verification Outcome |
| :---: | :--- | :---: | :--- |
| **Stage 13a** | **Windows MSVC + `triton-xpu` Unlock** (`run-train-xpu.ps1`) | **PROMOTED** | Installed VS 2026 Build Tools (`cl.exe 14.52.37025`) and added `Import-MsvcBuildEnv` in `run-train-xpu.ps1`, enabling `triton-xpu==3.9.0` / `torch.compile` on Windows |
| **Stage 13b** | **Cached BF16 RoPE** (`apply_rotary_emb`) | **SKIPPED** | Verified non-persistent `rope_cos` / `rope_sin` buffers already convert to `torch.bfloat16` under `.to(dtype=torch.bfloat16)`, making `.to(x.dtype)` a no-op |
| **Stage 13c** | **`torch.compile` `KahanBF16AdamW`** | **ROLLED BACK** | Isolated `N=4M` probe hit `8.47x` (`2.164 -> 0.256 ms`); full v1 hit `NaN` at step 2 across `56` `1D` buffers (`0 * rsqrt(0)` IGC fast-math); v2 (`v_hat >= 1e-30`) fixed NaNs (`rc=0`) but regressed `27.860 -> 28.528 s/step` (`+0.668 s`), warm `5..6=27.98/27.74 s`, `+120 MB` reserved (`11,996.0 MB`) from 356-param Dynamo dispatch overhead |
| **Probe 8** | **`FlexAttention` CPU `create_block_mask` + `.to('xpu:0')`** | **CLOSED** | CPU mask build (`0.72 s`) and `.to('xpu:0')` transfer succeeded, but `torch.compile(flex_attention)` raised `InductorError: SubgraphLoweringException` on `aten.index.Tensor` under `torch==2.15.0+xpu` |
| **Probe 6** | **Fused Strided `QK-Norm + RoPE`** (`.split().view().transpose(1,2)`) | **GREENLIT 13d** | Measured **`2.11x–3.68x`** kernel speedup (`1.77–1.85 ms` vs `3.90–6.64 ms`) with **`res_delta=+0.0 MB`** |
| **Stage 13d** | **Compiled Strided `QK-Norm + RoPE` (`compile_qk_rope: true`)** (`models/common.py`, `scripts/train_ncm.py`, `run-train-xpu.ps1`) | **PROMOTED** | RNG-free `warmup_compiled_qk_rope()` prevents checkpoint RNG/device errors (`--seed 42` preserved, eager fallback on error/missing `cl.exe`); 6-step gate **`27.860 -> 23.810 s/step` (`-14.5%`)**, `val_loss=7.801806` (`4.03e-5` delta), `reserved=11,844.0 MB` (`-32 MB`); live **`24.68 s/step`** |
| **Stage 14** | **Ops Hardening + `_ModeBalancedSampler`** (`scripts/train_ncm.py`) | **PROMOTED** | `save_every: 200`, `log_every` `status.json` `"state": "running"` heartbeat, weights-only `ncm_best.pt`, settled `baseline_commit_gb` min (`steps 3..15`, later given `max_commit_growth_gb=12.0` headroom for `+9 GB` checkpoint spikes), and discrete mode-bucket sampling for skewed curated subsets (`0.9855` dominant skew); **`186` tests passing** (`161` CPU + `25` CLI) |

### 11.3 Key Wave-2 Compiler & Kernel Findings (`xpu:0`)

1. **`triton-xpu` / IGC Fast-Math `0 * rsqrt(0) = NaN` & Dynamo Parameter Dispatch Overhead (Stage 13c):**
   - Although an isolated `N=4M` Triton probe ran **`8.47x`** faster (`2.164 ms -> 0.256 ms`), compiling full-model `KahanBF16AdamW` exposed two distinct failure modes:
     - **IGC Fast-Math `NaN` on Zero Gradients (v1):** Across `56` `1D` parameters/Kahan buffers where exact `grad == 0.0`, `triton-xpu` / Intel Graphics Compiler fast-math lowered `torch.sqrt(0.0)` into `0 * rsqrt(0) = NaN`, collapsing training loss to `NaN` by step `2`.
     - **356-Parameter Dispatch Tax (v2):** Adding a `v_hat >= 1e-30` floor eliminated all NaNs (`rc=0`, clean `gnorm`), confirming the root cause, yet TorchDynamo dispatch overhead across `356` parameter tensors regressed `mean(3..6)` from `27.860 s` to `28.528 s/step` (`+0.668 s/step`, warm `5..6=27.98/27.74 s`) and increased reserved VRAM by `+120 MB` (`11,876 -> 11,996.0 MB`). Stage 13c was rolled back cleanly.
2. **Checkpoint-Deferred Lazy Compile Failure & RNG-Free Pre-Warmup (Stage 13d):**
   - Cold-compiling `QK-Norm + RoPE` inside `torch.utils.checkpoint(..., use_reentrant=False)` failed with a lazy device/RNG state `RuntimeError`.
   - **`warmup_compiled_qk_rope()` (`scripts/train_ncm.py`):** Runs a minimal RNG-free (`torch.zeros` / `torch.ones`) warmup **before** `_enable_gradient_checkpointing`, preserving exact `--seed 42` RNG trajectories and falling back cleanly to eager execution with a warning if `cl.exe` is missing or compilation/runtime execution fails (also exposed via `--no-compile-qk-rope`).
   - **6-Step `xpu:0` `--seed 42` Parity Gate (Stage 10 vs Stage 13d):**

| Metric (`xpu:0`, 6 Steps) | Stage 10 Baseline (`dropout: 0.0`) | Stage 13d (`compile_qk_rope: true`) | Delta |
| :--- | :---: | :---: | :---: |
| **Step Latencies (`1..6`)** | `—` | `[40.84, 33.63, 26.19, 25.16, 21.86, 22.03] s` | `rc=0`, zero warnings/fallbacks |
| **`mean(2..6)`** | `29.824 s/step` | **`25.774 s/step`** | **`-4.050 s/step`** |
| **`mean(3..6)`** | `27.860 s/step` | **`23.810 s/step`** | **`-4.050 s/step` (`-14.5%`)** |
| **Warm `5..6`** | `25.68–26.27 s/step` | **`21.95 s/step`** | **`-3.73 to -4.32 s/step`** |
| **`val_loss` / `gnorm`** | `7.801846` | **`7.801806`** (identical `gnorm`) | `4.03e-5` |
| **`max_allocated` / `reserved`** | `10,777.2 MB` / `11,876.0 MB` | **`10,746.0 MB`** / **`11,844.0 MB`** | `-31.2 MB` / **`-32 MB`** |
| **Host Commit** | `17.0 GB` | **`16.9 GB`** | `-0.1 GB` |

   - **Live Stage 13d Production Window (`steps 3282..3300`, `desktop_yield_ms=15`):** Sustained **`24.68 s/step`** (`444.22 s / 18`, `vram=9562 MB`).

### 11.4 Stage 14 Operational Hardening & Mode-Balanced Curated Sampling

- **Operational Hardening (`scripts/train_ncm.py`):**
  - `save_every: 200` (down from `500`), reducing maximum uncheckpointed step loss on restart/recycle.
  - `log_every` `status.json` heartbeat (`"state": "running"`), keeping supervisor health telemetry current between checkpoint intervals.
  - Weights-only `ncm_best.pt` (omits `"optimizer"` state) paired with full-state `ncm_latest.pt`.
  - Settled `baseline_commit_gb`: takes the minimum process commit across steps `3..15` since resume instead of a single step-3 sample, paired with **`max_commit_growth_gb=12.0`** to tolerate the temporary `~+9 GB` (`17 -> 26 GB`) commit spike during checkpoint serialization.
- **Mode-Balanced Sampler (`_ModeBalancedSampler`, `_build_mode_balanced_sampler`):**
  - Inspects mode distribution on the curated training partition (`822,140` rows in V1) and engages automatically when `>= 2` valid modes are present and the dominant mode fraction exceeds **`0.70`** (V1 curated data exhibited **`0.9855`** dominant skew).
  - Samples across discrete mode buckets using a deterministic per-epoch `torch.Generator`, keeping minority modes well-represented without altering validation (`_build_stratified_eval_subset`) or reproducibility.
- **CPU & CLI Verification (Stage 14 Baseline):** `161 passed, 7 deselected` CPU tests (`NCM_DEVICE=cpu`) + `25 passed` CLI tests = **`186 passed`** (expanded to **`267 passed`** in Section 12.4).

---

## 12. V2 Stage-1 Tokenizer, Balanced Shards, Wave-3 Optimization & WDDM Allocator Findings

### 12.1 V2 Stage-1 VQ-VAE & Balanced Memmap Shards (`data/memmap/`)

- **Stage-1 VQ-VAE V2 (`xpu:0`, 25,000 steps):**
  - **Architectural & Mixture Changes:** Enabled optional `pad_token_id=50257` masking inside VQ-VAE `Encoder` (`models/vae.py`) plus pre-quant pad zeroing (`VQVAE._encode_pre_quant`, `models/vqvae.py`), relative codebook dead-code restart scaling (`restart_relative_frac=0.1`, `models/quant.py`), a `50%` structured block mix (`dsl_mix_ratio=0.50`, `2,188,625` structured blocks + `4,220,290` prose blocks = `6,408,915` samples), `bs=32x1`, `kmeans_init_batches=32`, `eos_loss_weight=2.0`, and `pad_loss_weight=0.01`.
  - **Verified Step `25,000` Metrics (`1,479 MB` alloc VRAM, `~6.6–6.9s` / 20 steps, `~0.33s/step`):**

| Metric | V1 Baseline | V2 Result (`step 25,000`) | Notes |
| :--- | :---: | :---: | :--- |
| **`val_loss`** | `2.7682` | **`1.0918`** | `-1.6764` (`-60.6%`) |
| **`val_recon`** | `1.7053` (best) | **`0.3306`** | `-1.3747` (`-80.6%`) |
| **`alive` (7 levels)** | `0.266` (`20`-step util) | **`1.000`** | `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` on exported `tokenizer.pt` |
| **Oracle Fidelity** | — | **`oracle_eos_exact=0.995`**, **`oracle_tok_acc=94.87%`** | Near-exact length/EOS & token reconstruction on held-out structured sequences |

- **V2 Offline Pre-Encoding & Rebalanced Shards (`scripts/preencode_concepts.py`):**
  - Ran `preencode_concepts.py` (`xpu:0`, `bfloat16`, excluding `"eval"` from `unigrams.pt`) to encode `train_wide` (`2,188,625` rows, `3219.21s`), `train_curated` (`218,016` rows, `321.07s`), and `eval` (`5,440` rows, `8.52s`) into `gt_idx_508.bin`.
  - Rebalancing the curated shard dropped dominant mode skew from **`98.55%` -> `39.01%`** (`0.3901`) while expanding minority-mode coverage across training (`698 -> 28,303` rows, `40.5x`) and held-out evaluation (`0 -> 812` rows).

### 12.2 Wave-3 Single-Variable `xpu:0` `--seed 42` A/B Benchmark (6-Step Short Gate)

| Metric (`xpu:0`, 6 Steps) | W3-A (V2 Baseline) | W3-B (`--triton-kahan-adamw`) | W3-C (`+ --prefix-bucket-size 128`) |
| :--- | :---: | :---: | :---: |
| **Status** | Baseline | **PROMOTED** (`triton_kahan_adamw: true`) | **6-step pass; reverted after 940-step WDDM fragmentation** |
| **Key Settings** | `compile_qk_rope: true`, `triton_kahan_adamw: false`, `prefix_bucket_size: 256`, `level_loss_weight_power: 0.5` | 3 static `@triton.jit` kernels (step 1 compiles kernels) | `12` static buckets (`128..1536`) on top of W3-B |
| **Step Latencies (`1..6`)** | `[25.74, 29.06, 27.37, 25.75, 27.95, 25.43] s` | `[31.16, 26.26, 26.91, 25.39, 27.22, 24.50] s` | `[24.22, 23.99, 25.60, 23.76, 25.57, 23.30] s` |
| **`mean(2..6)`** | `27.112 s` | `26.056 s` (`-1.056 s` vs W3-A) | `24.444 s` (`-1.612 s` vs W3-B) |
| **`mean(3..6)`** | `26.625 s` | **`26.005 s`** (`-0.620 s`, **`-2.3%`** vs W3-A) | `24.558 s` (`-1.447 s`, `-5.6%` vs W3-B; `-7.8%` vs W3-A) |
| **Warm `5..6`** | `26.69 s` | `25.86 s` | `24.44 s` |
| **`val_loss`** | `8.049536` | `8.049546` (`1.08e-5` delta, identical `gnorm`) | `8.049549` (`2.35e-6` delta vs W3-B) |
| **`reserved` / `max_alloc` / `commit`** | `11,518.0 MB` / `10,743.7 MB` / `16.5 GB` | `11,900.0 MB` / `10,743.6 MB` / `16.6 GB` | `11,850.0 MB` / `10,746.8 MB` / `16.7 GB` |
| **Health** | `rc=0` | `rc=0`, zero warnings/NaNs | `rc=0` at 6 steps; fragmented over 940 live steps |

- **Static `@triton.jit` Kernels vs `torch.compile` (`KahanBF16AdamW`):** Implementing only `3` static `@triton.jit` kernels (`_kahan_2d_stats_kernel`, `_kahan_2d_update_kernel`, `_kahan_1d_update_kernel` in `scripts/train_ncm.py`) avoided the `356`-parameter TorchDynamo graph dispatch overhead that caused Wave-2 Stage 13c (`torch.compile`) to regress `+0.668s`.

### 12.3 Long-Horizon WDDM Prefix-Bucket Fragmentation Lesson (`128` vs `256`)

Short 6-step microbenchmarks do not expose caching-allocator steady-state behavior on Windows WDDM:

- **6-Step Illusion vs 940-Step Reality:** In the 6-step benchmark, `prefix_bucket_size=128` (`12` static shapes: `128..1536`) measured faster (`24.56s` `mean(3..6)`, `11,850 MB` reserved) than `prefix_bucket_size=256` (`26.01s`, `11,900 MB` reserved with Triton Kahan AdamW), and even held `23.78 s/step` over the initial `steps 2..20` (`reserved=11,932 MB`, `max_alloc=10,754 MB`, `commit=16.6 GB`).
- **Allocator Fragmentation & WDDM Spill Knee:** Over **`940` live steps**, cycling through `12` distinct sequence shapes fragmented the XPU caching allocator up to **`12,924 MB` reserved**, pushing the process across the Windows WDDM shared-memory spill knee and degrading live step time to **`27.6–31.9 s/step`**.
- **Production Resolution (`prefix_bucket_size=256`):** Reverting to `prefix_bucket_size=256` (`6` coarse shapes) kept `reserved_mb` steady around **`11.5–12.2 GB`** across **`7,200+` continuous steps** without hitting WDDM spill—confirming that on `16 GB` WDDM XPU devices, **fewer static bucket shapes beat finer pad trimming** over multi-thousand-step runs.

### 12.4 Live V2 Stage-2 10,000-Step Milestone & Test Verification

- **10,000-Step Live Milestone (`1.32B` Structured Variable-Length Text/DSL Workload, `7` VQ Levels, `256`-Token Output):**
  - Reached **`10,000 / 50,000` steps** cleanly with **`val_loss` descending monotonically from `6.8350 -> 3.4928`** across **20 consecutive 500-step evals** (`L0_acc` rising **`2.3% -> 23.4%`**).
  - All 7 codebook levels (`L0..L6`) descended cleanly without collapse.
  - Warm Intel Arc A770 `bfloat16` inference measured **`~268 ms/item`** (`batch=2`).
- **Test Verification (`NCM_DEVICE=cpu` & Post-Promotion Subset):**
  - **Full CPU & CLI Suites:** **`242 passed`** CPU/non-XPU tests + **`25 passed`** CLI tests (`tests/test_cli_orchestration.py`) = **`267 passed`** without active GPU.
  - **Wave-3 Core & Training Subset (Post-Promotion):** **`172 passed`** across `tests/test_xpu_core.py` and `tests/test_xpu_training.py`.
