# Single-16GB-GPU NCM Notes (Intel Arc A770 / XPU)

We have been running and training Next-Concept Modeling (NCM) on a single 16 GB Intel Arc A770
(`xpu:0`, `15,933 MB` dedicated VRAM, `~14.2 GB` safe WDDM ceiling) under Windows 11 with
PyTorch `2.15.0+xpu` and `triton-xpu==3.9.0`. Full lab notes and numbers are in
[SINGLE_GPU_NCM_IMPROVEMENTS.md](./SINGLE_GPU_NCM_IMPROVEMENTS.md).

## Summary

- Upstream BF16 checkpoints match reference behavior on `xpu:0`: TinyStories runs in `260.8 ms`
  (`batch=1`, `857 MB` VRAM) and `348.6 ms` (`batch=16`, `1,265 MB` VRAM, `13.0x` faster than a
  24-thread i7-13700K CPU), and Sudoku-Hard solves `53/64` (`82.81%`) in `10.91s` (`< 2 GB` VRAM).
- A 1.32B-parameter structured text/DSL run (`103.35M` Stage-1 VQ-VAE + `1,217.01M` Stage-2
  `NextConceptTransformer`, 7 VQ levels, 256-token output) fits in 16 GB via pure-PyTorch
  `KahanBF16AdamW` (`~8.1 B/param`, `9,561–9,569 MB` steady VRAM), split prefix/target
  `block_diagonal` SDPA (`-1,962 MB` reserved VRAM, `32.0–32.8s/step` live), compiled strided
  QK-Norm + RoPE (`~24.68 s/step` live), and static `256`-token prefix buckets (`11,500–12,200 MB`
  steady reserved over `7,200+` steps).
- At `10,000 / 50,000` Stage-2 steps, `val_loss` dropped monotonically from `6.8350` to `3.4928`
  across twenty 500-step evals, `L0_acc` rose from `2.3%` to `23.4%`, all 7 levels (`L0..L6`)
  are descending cleanly, and warm A770 BF16 inference runs around `268 ms/item` (`batch=2`).
- Stage-1 VQ-VAE dead-code collapse was fixed via `Encoder` `key_padding_mask`
  (`pad_token_id=50257`), pre-quant pad zeroing in `VQVAE._encode_pre_quant()`,
  `restart_relative_frac=0.1`, and `eos_loss_weight=2.0` / `pad_loss_weight=0.01`, moving
  `val_recon` from `1.7053` to `0.3306` (`val_loss` `2.7682 -> 1.0918`), `alive=1.000` across
  all 7 levels, and `oracle_eos_exact=0.995` over 25k steps (`1,479 MB` VRAM).
- Lossless right-pad prefix trimming in KV-cached `generate()` (`p_eff`, aligned RoPE,
  `return_latent=True`) gave `5.56x` on A770 BF16 (`1,219.2 -> 219.4 ms/item`) and `11.04x` on
  CPU FP32 (`40,975.3 -> 3,710.7 ms/item`, `1016/1016` `torch.equal`).
- Platform fixes cover `has_fp64=0` on Arc and MPS (`supports_fp64()` keeping `pick_tokens` in
  FP32), SDPA fallback for `FlexAttention`, `RMSNorm` BF16 alignment, `.mean(dim=0)` XPU `NaN`
  avoidance, and periodic worker recycles instead of `torch.xpu.empty_cache()`.

## Upstream PRs

- Open PRs: [HazyResearch/ncm#31](https://github.com/HazyResearch/ncm/pull/31),
  [HazyResearch/ncm#32](https://github.com/HazyResearch/ncm/pull/32), and
  [HazyResearch/ncm#33](https://github.com/HazyResearch/ncm/pull/33). Other isolated fixes
  (`_TiedCodebookHead` FP32 precision, `enable_resize_matmuls`, VQ-VAE pad isolation, split
  SDPA, prefix trimming, `RMSNorm` alignment, and `KahanBF16AdamW`) are ready if helpful.
