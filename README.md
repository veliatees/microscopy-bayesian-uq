# Microscopy Bayesian Uncertainty Quantification (`microscopy-bayesian-uq`)

A focused benchmark comparing **Single Softmax**, **Monte Carlo Dropout**, and **Deep Ensembles** for cell-nucleus segmentation on microscopy data (**BBBC038v1**), testing whether predictive uncertainty separates **data noise (aleatoric)** from **unseen imaging modalities (epistemic / OOD)** when models fail outside their training distribution.

## Motivation

Standard microscopy segmentation models achieve high accuracy on curated training sets, yet fail silently when deployed on degraded frames (out-of-focus blur, sensor noise) or unseen experimental modalities and organisms. To support reliable automated analysis and selective human review, a model needs to separate two failure sources:

- **Aleatoric uncertainty (data ambiguity):** irreducible image degradation such as defocus blur or sensor noise.
- **Epistemic uncertainty (model ignorance):** disagreement caused by encountering an unseen domain or imaging modality, which can be reduced by annotating targeted new examples.

## Experimental Design

- **Dataset:** BBBC038v1 (`stage1_train`, 670 microscopy images with expert instance masks; Broad Bioimage Benchmark Collection, CC0). Downloaded automatically on first run (not stored in the repository).
- **Zero-leakage ID / OOD split:**
  - **In-distribution (ID):** fluorescence images only (546 total -> 382 train / 81 val / 83 test).
  - **Corrupted ID (aleatoric stress test):** the 83 fluorescence test images degraded with Gaussian defocus blur (`sigma=2.0`) and additive sensor noise (`std=0.4`, fixed per-image seeds).
  - **Out-of-distribution (epistemic stress test):** all 108 histology and 16 brightfield images (124 images total), strictly held out from training and validation.
- **Model:** 4-level 3-class U-Net (`background / nucleus interior / inner boundary`, `base=16`, 1.94M parameters) with spatial `Dropout2d(p=0.2)` in deeper encoder, bottleneck, and decoder blocks. Boundary pixels are weighted 3x in `CrossEntropyLoss`. Full-resolution inference uses reflect padding to multiples of 16.
- **Methods compared (identical splits):**
  1. `single_softmax`: deterministic single forward pass (`seed=0`).
  2. `mc_dropout_15`: same trained model (`seed=0`) with BatchNorm locked in eval mode and `Dropout2d` active over 15 stochastic passes.
  3. `deep_ensemble_3`: 3 independently initialized models (`seeds 0, 1, 2`, 20 epochs each, best validation Dice checkpoint kept).
- **Evaluation metrics:** Foreground Dice (`Dice`), selective Dice after rejecting the 20% most uncertain images (`Dice @80%`), foreground-only Expected Calibration Error (`FG ECE`, evaluated strictly on predicted or true nucleus + boundary pixels to avoid background-dominated inflation), mean foreground aleatoric/epistemic uncertainty (mutual information decomposition `Epistemic = H[E[p]] - E[H[p]]`), and ID-vs-OOD `AUROC`.

## Results

All numbers are recorded directly in [`results/metrics.json`](results/metrics.json).

| Method | Split | Dice | Dice @80% | FG ECE (lower = better) | Aleatoric | Epistemic |
|---|---|---:|---:|---:|---:|---:|
| **Single Softmax** | Clean Fluorescence (ID, n=83) | 0.918 | 0.937 | 0.085 | 0.427 | 0.000 |
| **Single Softmax** | Blur + Noise (Corrupt ID, n=83) | 0.844 | 0.861 | 0.165 | 0.558 | 0.000 |
| **Single Softmax** | Unseen Histology/BF (OOD, n=124) | 0.027 | 0.032 | 0.670 | 0.855 | 0.000 |
| **MC Dropout (T=15)** | Clean Fluorescence (ID, n=83) | 0.917 | 0.937 | 0.084 | 0.427 | 0.001 |
| **MC Dropout (T=15)** | Blur + Noise (Corrupt ID, n=83) | 0.845 | 0.861 | 0.164 | 0.558 | 0.002 |
| **MC Dropout (T=15)** | Unseen Histology/BF (OOD, n=124) | 0.026 | 0.031 | 0.672 | 0.851 | 0.011 |
| **Deep Ensemble (M=3)** | Clean Fluorescence (ID, n=83) | **0.921** | **0.942** | 0.085 | 0.423 | 0.015 |
| **Deep Ensemble (M=3)** | Blur + Noise (Corrupt ID, n=83) | **0.845** | 0.858 | **0.149** | **0.569** | 0.025 |
| **Deep Ensemble (M=3)** | Unseen Histology/BF (OOD, n=124) | 0.058 | 0.068 | **0.566** | 0.782 | **0.097** |

### OOD Detection (Clean Fluorescence vs. Unseen Histology/Brightfield)

| Method | AUROC (Total Uncertainty) | AUROC (Epistemic Only) |
|---|---:|---:|
| Single Softmax | 0.917 | 0.500 *(cannot estimate epistemic)* |
| MC Dropout (T=15) | 0.939 | 0.903 |
| **Deep Ensemble (M=3)** | **0.968** | **0.996** |

### Key Findings

1. **Clean aleatoric vs. epistemic separation:** Under synthetic blur and noise (`test_id_corrupt`), Deep Ensemble aleatoric uncertainty rises by 35% (`0.423 -> 0.569`) while epistemic disagreement stays low (`0.015 -> 0.025`). Under unseen histology (`test_ood`), segmentation collapses (`Dice = 0.058`), and epistemic uncertainty jumps **6.3x** (`0.015 -> 0.097`), flagging OOD images at **0.996 AUROC**.
2. **MC Dropout vs. Deep Ensemble trade-off:** MC Dropout detects unseen modalities reasonably well (`0.903` epistemic AUROC) at 1x training cost, but its variance remains narrow around a single mode (`0.011` on OOD) and it does not improve foreground calibration (`FG ECE = 0.672` vs. `0.670` baseline). A 3-member Deep Ensemble delivers both substantially better OOD detection (`0.996`) and lower miscalibration under shift (`FG ECE 0.149` under blur, `0.566` on OOD).
3. **Selective abstention works in-distribution:** Rejecting the 20% highest-uncertainty fluorescence test frames lifts Deep Ensemble Dice from `0.921` to `0.942`.

![Deep Ensemble Uncertainty on ID vs OOD](results/id_vs_ood_uncertainty.png)

### Inside the U-Net

Mean channel activations across `enc1` through `bottleneck` to `dec1` on a held-out fluorescence image, illustrating spatial downsampling, global compression, and skip-connection boundary recovery:

![U-Net Layer Activations](results/unet_layers.png)

![Training Curves](results/training_curves.png)

## Active Learning Simulation (`src/active_learning.py`)

Starting from **30 labeled fluorescence images**, we placed **160 unlabeled images** (`100` fluorescence + `60` held-out histology/brightfield) in a pool and kept `83` fluorescence (`eval_id`) and `64` histology/brightfield (`eval_ood`) strictly untouched for testing. Over 2 rounds (`+20` labels/round -> `30 -> 50 -> 70`), we compared **Random** vs. **Top-k Epistemic (3-seed Deep Ensemble)** acquisition:

| Round (Labeled) | Random `picked_ood` | Random OOD Dice | Random ID Dice | Epistemic `picked_ood` | Epistemic OOD Dice | Epistemic ID Dice |
|---|---:|---:|---:|---:|---:|---:|
| Round 0 (`n=30`) | 0 | 0.000 | 0.908 | 0 | 0.000 | 0.908 |
| Round 1 (`n=50`) | 7 / 20 | **0.717** | 0.897 | **20 / 20** | 0.679 | **0.905** |
| Round 2 (`n=70`) | 5 / 20 | 0.717 | **0.906** | **18 / 20** | **0.746** | 0.901 |

**Key Active Learning insight (honest failure mode observed):**
- Without seeing any modality labels, epistemic acquisition automatically targeted the unseen modality (**38 / 40** queried images across 2 rounds vs. **12 / 40** for random).
- In Round 1, pure top-k epistemic sampling slightly lagged random (`0.679` vs. `0.717`) despite picking 20/20 OOD images — a known **batch active-learning failure mode** where selecting only the highest-disagreement extremes without a diversity term over-concentrates on atypical outliers instead of representative examples. By Round 2 (`n=70`), random plateaued (`0.717`) while epistemic pulled ahead (`0.746`) while retaining fluorescence performance (`0.908 -> 0.901`).

![Active Learning OOD Adaptation and ID Retention](results/active_learning.png)

## Limitations

- Evaluates pixel-level foreground Dice and foreground calibration rather than watershed instance AP (instance-level merge/split error taxonomy on BBBC038 was analysed separately in [`nuclei-segmentation`](https://github.com/veliatees/nuclei-segmentation)).
- Uses synthetic Gaussian blur and additive noise as a controlled proxy for live-cell optical degradation; real time-lapse microfluidic datasets introduce additional temporal drift and photobleaching effects.
- MC Dropout uses a fixed rate (`p=0.2`) on deeper blocks without post-hoc temperature scaling.

## Repository Structure

```text
src/
  data.py          # BBBC038 download, 3-class masks, ID/OOD split, Dataset, padding, blur/noise
  model.py         # 4-level BayesianUNet with spatial Dropout2d and BatchNorm-safe MC mode
  uncertainty.py   # Single / MC Dropout / Ensemble predictors, entropy decomposition, FG Dice & ECE
  train_eval.py       # 3-seed training, 3-split benchmark, layer hooks, and self-contained HTML report
  active_learning.py  # Pool-based Active Learning (Random vs. Epistemic Ensemble acquisition)
scripts/
  run_on_kaggle.py # Optional single-file bundle runner for Kaggle GPU
results/           # Recorded metrics.json and summary figures
```

## Run Locally

```bash
pip install -r requirements.txt
python3 -m src.train_eval
open out/report.html
python3 -m src.active_learning
```

Runs on CUDA, Apple Silicon MPS (~28 min for all 3 ensemble seeds + evaluation), or CPU.
