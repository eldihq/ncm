# Single-16GB-GPU NCM Engineering Notes (Intel Arc A770 / XPU)

Executive index of verified benchmarks, memory/speed optimizations, and WDDM/XPU driver findings from running and training `1.32B`-parameter Next-Concept Modeling (NCM) on a single `16 GB` Intel Arc A770 (`xpu:0`, Windows 11 WDDM, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`).

For full architectures, equivalence proofs, and per-stage telemetry, see [`SINGLE_GPU_NCM_IMPROVEMENTS.md`](./SINGLE_GPU_NCM_IMPROVEMENTS.md).

---

## Upstream Checkpoint Parity (`xpu:0`, `bfloat16`)

| Benchmark | Hardware / Precision | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **TinyStories (`batch=1`)** | Arc A770 16GB BF16 | **`260.8 ms`** (`857 MB` VRAM) | Clean parity vs upstream reference |
| **TinyStories (`batch=16`)** | Arc A770 16GB BF16 | **`348.6 ms`** (`1,265 MB` VRAM) | **`13.0x` speedup** vs 24-thread `i7-13700K` CPU |
| **Sudoku-Hard** | Arc A770 16GB BF16 | **`53/64` (`82.81%`)** in **`10.91s`** | `< 2 GB` VRAM |

---

## Single-16GB `1.32B` Training Memory & Speed Stack

All training optimizations preserve baseline mathematics (`0.0` or `<= 4e-5` parity delta; no lossy approximations).

| Component / Optimization | Impact on `xpu:0` (16 GB) | Key Operational Insight |
| :--- | :--- | :--- |
| **`KahanBF16AdamW` + 3 Static `@triton.jit` Kernels** | **`~8.1 B/param`** (`7,242 MB` post-`zero_grad`, `9,561–9,565 MB` active); **`-2.3%`** (`26.625 -> 26.005 s/step`) | Pure-PyTorch factored Adafactor + BF16 Kahan residual fits `1.32B` in `16 GB`; 3 static Triton kernels beat `torch.compile` (`+0.668s` Dynamo tax across 356 tensors) |
| **Split Prefix/Target `block_diagonal` SDPA** | **`-1,962 MB` reserved VRAM** (`13,912 -> 11,950 MB`), **`-16.0%`** benchmark / **`-26%`** live | Splits `P x P` prefix and `T x (P + T)` target attention instead of a monolithic `(P+T)^2` mask |
| **Compiled Strided `QK-Norm + RoPE` (`compile_qk_rope`)** | **`-14.5%` step time** (`27.860 -> 23.810 s/step` gate; `24.68 s/step` live), `-32 MB` reserved | Requires RNG-free `warmup_compiled_qk_rope()` before gradient checkpointing to preserve seed & avoid lazy compile errors |
| **Prefix Bucketing (`bucket=256` vs `bucket=128`)** | **`11.5–12.2 GB` steady reserved** across **`7,200+` steps** (`bucket=256`) | `bucket=128` (`12` shapes) looked faster in 6-step gates (`24.56s` vs `26.01s`) but fragmented XPU allocator to **`12,924 MB`** by step `940` (WDDM spill knee: `27.6–31.9 s/step`); fewer shapes (`bucket=256`) win long runs |
| **Windows Checkpoint Commit-Spike Guard** | Prevents false-positive worker recycles | Checkpoint serialization spikes Windows commit **`~+9 GB`** (`17 -> 26 GB`); set **`max_commit_growth_gb=12.0`** (vs `6.0 GB`) above settled baseline (`steps 3..15`) |
| **1.32B Stage-2 Milestone (`10,000 / 50,000` steps)** | **`val_loss 6.8350 -> 3.4928`** monotonic across 20 evals; **`L0_acc 2.3% -> 23.4%`** | Structured variable-length text/DSL workload (`1.32B`, `7` VQ levels, `256`-token output); all `L0..L6` levels descending cleanly; warm A770 BF16 inference **`~268 ms/item`** (`batch=2`) |

---

## Stage-1 VQ-VAE Dead-Code Collapse Fix

| Metric | V1 Baseline | V2 Fix (`step 25,000`) | Mechanism |
| :--- | :---: | :---: | :--- |
| **`val_recon` / `val_loss`** | `1.7053` / `2.7682` | **`0.3306`** / **`1.0918`** | `pad_token_id=50257` encoder masking (`key_padding_mask`) + pre-quant pad zeroing |
| **Codebook `alive` (7 levels)** | `0.266` (20-step util) | **`1.000`** (`[1.0]*7`) | `restart_relative_frac=0.1` scales dead-code restarts to per-level batch mass |
| **Oracle Reconstruction** | — | **`oracle_eos_exact=0.995`** (`94.87%` tok acc) | `eos_loss_weight=2.0`, `pad_loss_weight=0.01`, `50%` structured mix (`1,479 MB` VRAM) |

---

## Inference Optimizations & Cross-Accelerator Pitfalls

- **Lossless Right-Pad Prefix Trimming (`query_level0=True` KV-Cached `generate()`):**
  - **`5.56x` faster on Intel Arc A770 BF16** (`1,219.2 -> 219.4 ms/item`, `batch=2`) and **`11.04x` faster on CPU FP32** (`40,975.3 -> 3,710.7 ms/item`, `1016/1016` `torch.equal` parity).
- **Windows / XPU / MPS Pitfalls & Guards:**
  - **`FP64` Absence:** Consumer Intel Arc (`has_fp64=0`) and MPS lack native FP64; gate with `supports_fp64()` and keep optimizer/stat accumulators in `float32`.
  - **`FlexAttention` Failures:** `torch.compile(flex_attention)` raises `InductorError` on `torch==2.15.0+xpu`; bypass on `xpu` and `mps` via `_should_use_flex_attention()`.
  - **`empty_cache()` Leak & Crash:** Per-step `torch.xpu.empty_cache()` leaks `~1.2 GB/hr` in Level Zero WDDM, and mid-run cache trimming triggers deterministic `ze_intel_gpu64.dll` `0xC0000005` crashes at `0x404ed4` (`--max-reserved-vram-mb 0 --xpu-memory-fraction 0` fixes it).
  - **XPU Reduction & IGC Fast-Math `NaN`s:** `.mean(dim=0/1)` on squared gradients triggers XPU `NaN`s (replace with explicit `sum / shape`), and `triton-xpu` lowers `sqrt(0.0)` to `0 * rsqrt(0) = NaN` without a `1e-30` variance floor.

---

## Upstream PRs & Available Contributions (`HazyResearch/ncm`)

- **Open Upstream PRs:**
  - [`HazyResearch/ncm#31`](https://github.com/HazyResearch/ncm/pull/31)
  - [`HazyResearch/ncm#32`](https://github.com/HazyResearch/ncm/pull/32)
  - [`HazyResearch/ncm#33`](https://github.com/HazyResearch/ncm/pull/33)
- **Additional Isolated, Tested Fixes Available Upstream:** `_TiedCodebookHead` FP32/BF16 precision alignment, VQ-VAE pad isolation + relative dead-code restart scaling, split prefix/target `block_diagonal` SDPA, lossless right-pad prefix trimming (`generate()` + training), `SelfAttention` QK-norm BF16 SDPA alignment, and `level_pos_embed` / CLI fixes.
