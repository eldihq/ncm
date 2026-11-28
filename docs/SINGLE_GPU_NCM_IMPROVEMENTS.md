# Running and Training 1.32B NCM on a Single 16 GB GPU

We have been running NCM inference and full two-stage training on a single 16 GB Intel Arc A770
(`xpu:0`, `15,933 MB` dedicated VRAM) under Windows 11 with Python `3.12.16`, PyTorch
`2.15.0+xpu`, and `triton-xpu==3.9.0` (plus Visual Studio 2026 Build Tools `cl.exe` for Triton
kernel compilation). On Windows WDDM, dedicated allocations above roughly `14.2 GB` start
spilling into shared system RAM and hurt throughput badly, so the goal across all of these
changes is to keep the working set under that ceiling without altering the model math.

## Baseline parity on Intel Arc A770

Before touching training, we ran the upstream BF16 checkpoints on `xpu:0` to check numerical
parity and baseline speed:

- TinyStories ran in `260.8 ms` at `batch=1` (`857 MB` VRAM) and `348.6 ms` at `batch=16`
  (`1,265 MB` VRAM), which is `13.0x` faster than our 24-thread i7-13700K CPU.
- Sudoku-Hard solved `53/64` puzzles (`82.81%`) in `10.91s` using less than `2 GB` of VRAM.

On Intel desktops with an integrated GPU, Level Zero exposes both the UHD Graphics 770 iGPU and
the discrete Arc A770. `xpu_compat.py` filters for discrete Arc devices
(`get_discrete_xpu_indices()`, `select_best_xpu_index()`) and sets `bfloat16` as the default
autocast dtype (`float16` hits a Windows SYCL assertion in mixed-precision attention and VQ
paths).

## Fitting 1.32B training into 16 GB

Our main testbed is a 1.32B-parameter structured text/DSL run (7 VQ levels, 256-token output),
split between a `103.35M` Stage-1 VQ-VAE (`enc=4, dec=4, dim=512, vocab=4096x7`) and a
`1,217.01M` Stage-2 `NextConceptTransformer` (`n_layer=24, n_head=32, n_embd=2048`,
`prefix_len=1536`, `508` concepts). Standard mixed-precision AdamW takes `16–18 B/param` for
FP32 master weights and moments, which blows past `14.2 GB` before activations, and
`bitsandbytes` is CUDA-only.

Two structural choices got us inside 16 GB:

- We pre-encode Stage-1 concept targets offline into `uint16` memory-mapped files
  (`gt_idx_508.bin`) using `scripts/preencode_concepts.py`. During Stage-2 training, only
  `vqvae.encoder.wte` and `vqvae.vq.idx_to_ncm_input` run on GPU, leaving the VQ-VAE encoder
  and decoder blocks idle.
- We wrote a pure-PyTorch `KahanBF16AdamW` optimizer in `scripts/train_ncm.py` paired with
  per-block gradient checkpointing. It stores BF16 weights, a BF16 `kahan_comp` residual, a BF16
  first moment, and Adafactor-style factored FP32 row/column second moments for 2D matrices
  (keeping full FP32 second moments only on tiny 1D norms and biases).

That puts steady memory at `~8.1 B/param`: `7,239–7,242 MB` allocated right after
`zero_grad(set_to_none=True)`, `9,561–9,569 MB` steady during training, and `11,588 MB` peak
allocated.

Three optimizer experiments stood out on XPU:

- Calling `.mean(dim=0)` or `.mean(dim=1)` on squared FP32 gradients inside `KahanBF16AdamW`
  produced `NaN`s on `xpu:0` on step 1, collapsing loss by step 20. Replacing `.mean()` with
  explicit `sum / shape` reductions, clamping second-moment estimates non-negative before
  `sqrt()`, and accumulating gradient norms in FP32 cleared it up immediately
  (`step 1: loss=7.8600` to `step 20: loss=7.7426` and `step 1540: loss=4.6826`).
- Wrapping `KahanBF16AdamW` in `torch.compile` hit an IGC fast-math `0 * rsqrt(0) = NaN` bug on
  zero-gradient 1D buffers until we added a `1e-30` variance floor. Even with NaNs fixed,
  TorchDynamo dispatch across 356 parameter tensors regressed step time by `+0.668s`
  (`27.860s -> 28.528s`). Replacing that with three static `@triton.jit` kernels
  (`_kahan_2d_stats_kernel`, `_kahan_2d_update_kernel`, `_kahan_1d_update_kernel`) avoided the
  dispatch tax and improved 6-step speed by `-2.3%` (`26.625s -> 26.005s` over steps 3..6,
  `val_loss` delta `1.08e-5`).
- We also tested slab-batched CPU optimizer offload (`cpu_offload=True`) with `S`-adaptive
  activation caching (`64M`-element slabs, lazy CPU weight shadows). It matched pure-GPU
  training bit-for-bit (`torch.equal` across steps 1..3) and dropped post-`zero_grad` VRAM to
  `2,591 MB`, but moving `~4.86 GB/step` over PCIe and pushing host commit to `38.9–40.1 GB`
  made steps `~3.5x` slower (`139.17s/step` vs `38.40s/step`). CPU offload makes sense for
  8–12 GB cards where GPU AdamW does not fit, not on a 16 GB card.

## Attention, RoPE, and prefix bucketing

On `torch==2.15.0+xpu`, `torch.compile(flex_attention)` fails lowering on `aten.index.Tensor`,
so `models/next_concept.py` routes `xpu` and `mps` through `F.scaled_dot_product_attention`.
Running unbucketed full-sequence attention (`S = 2,044`) initially took `74.4–75.2 s/step`.

| Change | Benchmark step time | Live step time | Notes |
| :--- | :---: | :---: | :--- |
| Unbucketed baseline (`S=2,044`) | n/a | `74.4–75.2s` | Initial bring-up |
| Static `256` prefix buckets + bool masks | `38.40s` (steps 1..3) | `40.8–52.6s` | `0.0` logit and loss delta |
| Split prefix/target `block_diagonal` SDPA | `37.90s` (`-16.0%` vs `45.14s`) | `32.0–32.8s` (`-26%`) | `-1,962 MB` reserved VRAM (`13,912 -> 11,950 MB`) |
| Compiled strided QK-Norm + RoPE (`triton-xpu`) | `23.810s` (`-14.5%` vs `27.860s`) | `~24.68s` | `val_loss` delta `4.03e-5` |
| Static Triton `KahanBF16AdamW` (`bucket=256`) | `26.005s` (`-2.3%` vs `26.625s`) | `25–26s` range | `11,500–12,200 MB` steady reserved |

Splitting attention into a `P x P` prefix pass and a `T x (P + T)` target pass (instead of
building a full `(P + T)^2` mask) gave our biggest VRAM savings (`-1,962 MB` reserved).
Switching additive `-inf` masks to boolean 4D SDPA masks trimmed mask memory further, and
idle-aware desktop pacing (using Win32 `GetLastInputInfo` to skip `15 ms` micro-step yields
once the desktop has been idle for 60s) shaved another `9.4%` off unattended benchmark steps
(`37.90s -> 34.34s`).

Compiling strided `QK-Norm + RoPE` via `triton-xpu` cut step time by `14.5%`
(`27.860s -> 23.810s/step`, `~24.68 s/step` live). Cold-compiling inside
`torch.utils.checkpoint(..., use_reentrant=False)` failed with a lazy device/RNG `RuntimeError`,
so we added an RNG-free `torch.zeros`/`torch.ones` warmup before wrapping blocks with
checkpointing, plus an eager fallback if `cl.exe` or compilation fails.

Prefix bucketing turned into a classic short-vs-long benchmark trap on Windows WDDM:

- Because trailing right-padding is already masked out by `prefix_pad_mask`, trimming each
  micro-batch to the rightmost non-pad token (`p_eff`) and slicing RoPE at `[0..p_eff-1]` and
  `[p_full:]` is mathematically lossless (`0.0` logit delta).
- Dropping bucket granularity from `256` to `64` (24 shapes) immediately bloated reserved VRAM
  by `+536 MB` (`11,950 -> 12,486 MB`) and slowed steps down.
- Testing `bucket=128` (12 shapes) looked promising in a 6-step run (`24.56s`, `11,850 MB`
  reserved vs `26.01s`, `11,900 MB` for `bucket=256`) and held `23.78 s/step` through step 20.
  Over `940` live steps, however, cycling 12 shapes fragmented the XPU caching allocator up to
  `12,924 MB` reserved, pushed the process over the WDDM spill knee, and slowed live steps to
  `27.6–31.9 s/step`.
- Going back to `bucket=256` (6 static shapes) kept reserved VRAM steady at `11,500–12,200 MB`
  across `7,200+` continuous steps. On 16 GB WDDM cards, fewer static shapes beat tighter pad
  trimming over long runs.

## Fixing VQ-VAE dead-code collapse and Stage-2 progress

Our initial Stage-1 VQ-VAE run suffered severe codebook collapse on variable-length sequences
(`val_recon=1.7053` best, `val_loss=2.7682`, 20-step utilization `0.266`). Right-padding tokens
were bleeding through `Encoder` self-attention and polluting pre-quant latents, while fixed
dead-code restart thresholds did not adapt to per-level batch mass.

We updated `models/vae.py`, `models/vqvae.py`, `models/quant.py`, and `scripts/train_vqvae.py`
to pass `key_padding_mask` (`pad_token_id=50257`) in `Encoder`, zero padded positions in
`VQVAE._encode_pre_quant()`, scale dead-code restarts with `restart_relative_frac=0.1`, and
train for 25,000 steps (`1,479 MB` VRAM) with `eos_loss_weight=2.0` and `pad_loss_weight=0.01`
on a 50/50 structured and prose mix (`6,408,915` blocks).

| Stage-1 metric | Initial run | Updated run (step 25,000) |
| :--- | :---: | :---: |
| `val_loss` | `2.7682` | `1.0918` |
| `val_recon` | `1.7053` (best) | `0.3306` |
| Codebook `alive` (7 levels) | `0.266` (20-step util) | `1.000` (`[1.0]*7`) |
| Oracle reconstruction | n/a | `oracle_eos_exact=0.995` (`94.87%` tok acc) |

With the updated tokenizer frozen, `scripts/preencode_concepts.py` encoded `2,412,081` rows
into `gt_idx_508.bin` while excluding the `"eval"` split from `unigrams.pt` calibration counts.
To handle skewed task mixtures in Stage-2 training (`0.9855` dominant mode skew before
rebalancing, `0.3901` after), `scripts/train_ncm.py` includes a deterministic mode-balanced
sampler (`_ModeBalancedSampler`) and a stratified 96-sample evaluation subset (`32 + 32 + 32`
across three modes in `14.30s`).

On the 1.32B-parameter structured text/DSL run (7 VQ levels, 256-token output), Stage-2 training
has reached `10,000 / 50,000` steps. Validation loss has fallen monotonically from `6.8350` to
`3.4928` across twenty consecutive 500-step evaluations, `L0_acc` has climbed from `2.3%` to
`23.4%`, all 7 hierarchy levels (`L0..L6`) are decreasing cleanly without collapse, and warm
A770 BF16 inference runs at `~268 ms/item` (`batch=2`).

## Inference speedups and mixed-precision fixes

Three changes cleaned up inference latency and precision across CPU and XPU:

- Lossless right-pad prefix trimming inside KV-cached `generate()` (`models/next_concept.py`)
  prefills only the active `p_eff` prefix tokens, slices RoPE across `[P - p_eff : P + L_cur]`,
  and supports `return_latent=True`. That sped up inference by `5.56x` on A770 BF16
  (`1,219.2 -> 219.4 ms/item`, `batch=2`) and `11.04x` on CPU FP32 (`40,975.3 -> 3,710.7 ms/item`,
  `1016/1016` `torch.equal` parity). Because CPU inference no longer depends on GPU contention,
  evaluation can run on CPU (`~3.7s/prompt`, `0 MB` VRAM) alongside active GPU training.
- `_TiedCodebookHead` now runs distance arithmetic in FP32 under BF16 autocast, paired with
  `enable_resize_matmuls` in `utils/fast_generation.py`.
- `RMSNorm` layers in `SelfAttention` were aligned so FP32/BF16 dtype mismatches do not trip
  SDPA.

## Windows, XPU, and MPS gotchas

Several platform quirks only showed up after multi-hour runs or across non-CUDA devices:

- Consumer Intel Arc (`has_fp64=0`) and Apple MPS do not support native FP64. `supports_fp64()`
  gates statistical accumulators and keeps `pick_tokens` and optimizer state in `float32`.
- Calling `torch.xpu.empty_cache()` every step leaked native Level Zero handles at `~1.2 GB/hr`
  on Windows (`ze_intel_gpu64.dll 1.15.39183.3`), eventually spilling `7.27 GB` to shared RAM
  and crashing throughput to `98.0s/step`. Worse, calling `empty_cache()` mid-run when reserved
  VRAM crossed a threshold caused deterministic `ze_intel_gpu64.dll` `0xC0000005` access
  violations at `0x404ed4` mid-step 4. Setting `max_reserved_vram_mb=0` and
  `xpu_memory_fraction=0` disables mid-run cache trimming; instead, `scripts/run_pipeline.py`
  cleanly recycles the worker every 500 steps to start a fresh Level Zero context (and coerces
  verified Windows `0xC0000409` DLL teardown exit codes when `status.json` and checkpoints are
  intact on disk).
- Saving a full Stage-2 checkpoint (`ncm_latest.pt`) temporarily bumps Windows process commit by
  `~+9 GB` (`17 -> 26 GB`) while CPU snapshots are assembled and written. Our initial
  `max_commit_growth_gb=6.0` recycle guard triggered false worker restarts on routine saves.
  Raising `max_commit_growth_gb` to `12.0 GB` above the settled minimum commit across steps
  `3..15`, snapshotting CPU state once per save step, keeping `ncm_best.pt` weights-only, and
  deleting loaded resume checkpoints right after `load_state_dict()` kept steady host commit
  down at `16.8–20.7 GB` (down from `28.5–39.2 GB`).

## Code layout, tests, and upstream status

The changes live across `xpu_compat.py`, `models/common.py`, `models/next_concept.py`,
`models/quant.py`, `models/vae.py`, `models/vqvae.py`, `scripts/train_vqvae.py`,
`scripts/preencode_concepts.py`, `scripts/train_ncm.py`, and `scripts/run_pipeline.py`. On CPU
and CLI suites without an active GPU, `267` tests pass (`242` CPU/non-XPU + `25` CLI), along
with `172` tests across `tests/test_xpu_core.py` and `tests/test_xpu_training.py`.

Initial portability and stability PRs are open upstream at
[HazyResearch/ncm#31](https://github.com/HazyResearch/ncm/pull/31),
[HazyResearch/ncm#32](https://github.com/HazyResearch/ncm/pull/32), and
[HazyResearch/ncm#33](https://github.com/HazyResearch/ncm/pull/33). The remaining isolated fixes
(`_TiedCodebookHead` FP32/BF16 precision alignment, `enable_resize_matmuls`, VQ-VAE pad
isolation and `restart_relative_frac` scaling, split prefix/target `block_diagonal` SDPA,
lossless right-pad prefix trimming, `RMSNorm` SDPA alignment, and `KahanBF16AdamW`) are ready
to upstream if helpful to maintainers.
