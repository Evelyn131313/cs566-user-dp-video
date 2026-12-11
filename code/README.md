# Code: User-Level Differential Privacy for Video Recognition

CS 566 course project (UW–Madison, Fall 2026), Evelyn Liu and Peiyuan Zhang.
Project page: https://evelyn131313.github.io/cs566-user-dp-video/

## Files

| File | What it does |
|---|---|
| `Charades_Final_Results.ipynb` | Full pipeline: Charades download, frozen VideoMAE feature extraction, user-disjoint split, PCA, DP-SGD with a video-level or user-level privacy unit, RDP accounting, all experiments (A/B/C, user scaling, D variants), figures and export. |
| `Charades_Slide_Figures.ipynb` | Lightweight figure notebook used for the slides: rebuilds Figures 1–4 from embedded result tables (NumPy, pandas, Matplotlib only). |

## Quick start

1. Open `Charades_Final_Results.ipynb` in Jupyter (Python ≥ 3.10).
2. In the first code cell, choose `MODE` and `ROOT`.
3. Select **Run All**. Missing packages are installed into the current kernel when `AUTO_INSTALL_MISSING = True`.

| `MODE` | Needs | What runs |
|---|---|---|
| `plot_only` (default) | nothing | Rebuilds the reported figures and tables from the embedded result summaries. Runs in seconds. |
| `train_from_cache` | Charades annotations, `clip_features.npy`, `feature_ok.npy` under `ROOT` | Rebuilds the split and PCA, runs the built-in checks, retrains all heads (96 A/B models, user-scaling and D runs) and evaluates on held-out test users. Runs on CPU. |
| `from_scratch` | internet access (or `Charades.zip` and `Charades_v1_480.zip` in `ROOT`) | Downloads Charades (resumable), extracts VideoMAE features (8 clips × 16 frames per video), then everything above. GPU recommended for extraction. |

The VideoMAE feature cache (≈ 240 MB) is not in this repository because it exceeds GitHub's file-size limit; `from_scratch` regenerates it.

## Main settings

`MCG-NJU/videomae-base-finetuned-kinetics` (frozen) → mean of 8 clip features → PCA to 128-d (fit on auxiliary users) + L2 → linear head (157 classes).
DP-SGD: Poisson sampling with 8 expected users per step, 10 expected epochs, LR 100, clipping C = 0.01, δ = 1e-5, RDP accountant (Opacus), seeds 0–2.
Video-DP clips each sampled video's gradient; User-DP averages each sampled user's video gradients and clips once. Both share the sampling rate, number of steps and noise multiplier.

## Notes

- The saved cell outputs come from a `train_from_cache` run on CPU.
- Built-in checks (analytic gradients, joint clipping, the k = 1 identity between Video-DP and User-DP, empty Poisson batches, privacy accounting, checkpoint round trip) run before any experiment.
- Hyperparameters were selected on auxiliary users; this tuning is not included in the privacy accounting, as is common in DP research benchmarks.
- Charades is distributed by the Allen Institute for AI for non-commercial research; download it from https://prior.allenai.org/projects/charades.
