# ViT-FCG-JEPA: Unsupervised Causal-Geometric Amortization and Null-Sink Attention for Distractor-Invariant 3D ViT World Models

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-0D9488.svg)](paper/vit_fcg_jepa_paper.pdf)
[![LaTeX Source](https://img.shields.io/badge/arXiv-LaTeX%20Source-2563EB.svg)](paper/main.tex)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25438233.svg)](https://doi.org/10.5281/zenodo.25438233)
[![License: MIT](https://img.shields.io/badge/License-MIT-E8A54B.svg)](LICENSE)
[![Test-Time Params](https://img.shields.io/badge/Test--Time%20Params-1.15M%20(17.2x%20smaller)-10B981.svg)](#architecture-overview)
[![Prior 2D Work](https://img.shields.io/badge/Prior%202D%20FCG--JEPA-10.5281%2Fzenodo.25182498-6366F1.svg)](https://doi.org/10.5281/zenodo.25182498)

**Author:** Stewart Rose-Innes ([`stewroseinnes@gmail.com`](mailto:stewroseinnes@gmail.com))  
**Zenodo Archive DOI:** [`10.5281/zenodo.25438233`](https://doi.org/10.5281/zenodo.25438233)  
**Foundational 2D Prior Work:** [`FCG-JEPA`](https://github.com/AgenticStew/fcg-jepa) (DOI: [`10.5281/zenodo.25182498`](https://doi.org/10.5281/zenodo.25182498))

---

## Executive Summary

Pre-trained Vision Transformer world models (`DINO-WM`, `SIGReg` / `LeWorldModel`, `Slow SVReg`, `AC-MTM`, `JEPA-Bisim`, `CF-JEPA`) perform strongly on clean laboratory benchmarks—**yet collapse catastrophically when natural-video backgrounds (`DAVIS-2017`) and 3D articulated occlusion are introduced without privileged proprioception or segmentation masks**. On `PointMaze-Medium`, official `19.85M`-parameter `DINO-WM` (native `frameskip=5`) drops from **`55.0%`** on Clean to **`1.7%`** on held-out unseen DAVIS videos; `AC-MTM` drops from **`78.3%`** to **`24.0%`** and erases dormant manipulanda (`Cube-Double` $R^2 = -0.43 / -0.37$).

**`ViT-FCG-JEPA v3.1`** scales Factorized Causal-Geometric JEPA to frozen `DINOv2 ViT-S/14` (`384D`) and Meta's `V-JEPA 2 ViT-L/16` (`1024D`) patch tokens while overcoming three 3D barriers: (1) the **Occlusion-Induced Background Identifiability Barrier** (broken via Stage 1.1 split-half gauge-aligned VIB conditioning), (2) **Multi-Object Collider Bias & Rare-Contact Erasure** (solved via Stage 1.2 residual causal pursuit, moving-event site merging, and unsupervised dormant-object stasis), and (3) **Zero-Shot Unseen-Video Distractor Generalization** (compiled via Stage 2B factored $O(d_c r_{\mathrm{sem}})$ $P_\perp$ orthogonal noise, 3-donor background CutMix, $z_{\mathrm{geo}}$-orthogonalized Parseval rejection with an unwhitened 2-condition $k_{\mathrm{nc}}$ guard, and a **`NullSinkPatchAdapter`**). All Stage-1/2A/2B auxiliaries are deleted via `del` prior to evaluation, yielding a Stage-1-buffer-free **`1,154,560`-parameter** (2D) / **`1,154,944`-parameter** (5D) / **`1,155,200`-parameter** (7D) world model—**`17.19×` smaller** and **`70.5×` faster CEM** (**`17.77×` faster GD**) than official `19.85M` `DINO-WM` on the exact matched Phase-7 planner.

<p align="center">
  <img src="paper/figures/fig1_hero_pareto_attention.png" alt="ViT-FCG-JEPA v3.1 Pareto Frontier and Unsupervised GT-Mask Attention Grounding" width="98%" />
</p>

---

## Architecture Overview

<p align="center">
  <img src="paper/figures/fig2_architecture.png" alt="ViT-FCG-JEPA v3.1 Three-Stage Factorized Architecture" width="98%" />
</p>

- **Stage 1 (Closed-Form Causal Discovery, Deleted Pre-Eval):** Per-patch centering + reduced-rank token ZCA + shot-cut gating $w_t^{\mathrm{cut}}$ (1.0) $\to$ split-half gauge-aligned VIB inverse-dynamics encoder $c_t^{(0)} \in \mathbb{R}^{16}$ breaking the occlusion identifiability barrier (1.1) $\to$ Pass-1 action-RFF Ridge ($k \in \{1,3,12\}$) + $16\times$ episode-permutation Empirical Wiener + hard-negative prototype sharpening, Fisher splitting, moving-event site merging, and Pass-2 residual causal pursuit (1.2) $\to$ unsupervised embodiment/object partition, strict zero-Tikhonov state ZCA, and an unwhitened 2-condition $y_{\mathrm{nc}}$ guard layered atop $16\times$ permutation Wiener (restoring $k_{\mathrm{nc}} = 14\text{--}19$ on DAVIS/DROID while staying $0$ on Clean Scene, Clean Cube-Single, and $2/3$ Clean PointMaze seeds) (1.3).
- **Stage 2A (Pure Vector-Space Geodesic Chart, Deleted Pre-Eval):** Rank-matched object/embodiment charts $(G_{\mathrm{obj}}, G_{\mathrm{emb}})$ with `0.0`-skip nonlinear topological decoders, one-sided `CAP-Reg`, innovation-kurtosis weights $\alpha_i$, and `VelocityDualBranchPredictor` with $k \in \{1,3\}$ Stasis Overshoot.
- **Stage 2B $\to$ Deployed World Model (`1.15M` Params, `0` Stage-1 Buffers):** Visual amortization into a shared `NullSinkPatchAdapter` (16 queries + 1 learned null-sink token $(k_{\mathrm{null}}, v_{\mathrm{null}})$) + `VelocityDualBranchPredictor`, trained with factored $O(d_c r_{\mathrm{sem}})$ $P_\perp$ orthogonal noise, 3-donor background CutMix, $z_{\mathrm{geo}}$-orthogonalized Parseval $y_{\mathrm{nc}}$ rejection, dormant-object stasis, and auxiliary inverse dynamics (all deleted before evaluation).

---

## Key Audited Results (100% Programmatic from [`results/master_audited_tables.json`](results/master_audited_tables.json))

### 1. Main 5-Seed Distracting OGBench-3D Shootout (Frozen DINOv2 ViT-S/14, Held-Out 30-Clip DAVIS Test Split)

| Method | Params | PM CEM SR | PM GD SR | CS Dorm. c0 R² | CD Dorm. c0/c1 | Scene Mean-5 R² | Mean X-Vid ↓ | CEM ms/step |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **ViT-FCG-JEPA v3.1 (Ours)** | `1,154,560` | **71.0 ± 6.5%** | 65.0 ± 14.6% | +0.868 ± 0.021 | `+0.71 / +0.80` | +0.432 ± 0.020 | `0.192` | `9.68` |
| ViT-FCG-JEPA v3 | `1,154,560` | 71.0 ± 8.9% | 64.0 ± 10.8% | +0.865 ± 0.034 | `+0.74 / +0.81` | +0.480 ± 0.142 | `0.207` | `9.68` |
| Official DINO-WM (19.85M) | `19,848,262` | 3.0 ± 2.7% | 4.0 ± 2.2% | +0.305 ± 0.000 | `-0.22 / -0.22` | -0.523 ± 0.000 | `1.377` | `682.51` |
| DINO-WM (1.15M) | `1,157,553` | 6.0 ± 4.2% | 4.0 ± 2.2% | +0.305 ± 0.000 | `-0.22 / -0.22` | -0.523 ± 0.000 | `1.377` | `29.58` |
| AC-MTM | `1,154,560` | 24.0 ± 18.2% | 24.0 ± 19.2% | +0.360 ± 0.091 | `-0.43 / -0.37` | -0.269 ± 0.017 | `0.405` | `10.26` |
| CF-JEPA | `1,153,120` | 17.0 ± 12.6% | 16.0 ± 11.9% | +0.244 ± 0.098 | `-0.79 / -0.76` | -0.571 ± 0.203 | `0.758` | `9.55` |
| JEPA-Bisim | `1,154,560` | 2.0 ± 2.7% | 1.0 ± 2.2% | +0.307 ± 0.077 | `-0.56 / -0.42` | -0.327 ± 0.133 | `0.775` | `9.62` |
| SIGReg | `1,154,560` | 5.0 ± 5.0% | 3.0 ± 4.5% | -0.994 ± 0.678 | `-2.54 / -3.09` | -1.826 ± 0.724 | `1.454` | `9.62` |
| Slow SVReg | `1,154,560` | 3.0 ± 4.5% | 2.0 ± 2.7% | -0.614 ± 0.190 | `-3.70 / -3.57` | -1.638 ± 0.346 | `1.472` | `9.91` |

- **Clean-First Anti-Handicapping (`T3` + `T1` native `fs=5`):** On Clean environments with zero distractors, `AC-MTM` beats `v3.1` on Clean PointMaze (`78.3%` vs `68.3%`), `SIGReg` achieves `+0.862` on Clean Cube-Single, `DINO-WM (1.15M)` leads Clean Scene (`+0.569`), and `Official DINO-WM (19.85M, fs=5)` solves `55.0%` CEM (`50.0%` GD) — proving zero baseline handicapping.
- **Compute-Matched Control (`T_COMPUTE`):** `v3.1` uses `2,443,520` true encoder frames (`S1.1 VIB 875,520 + S2B 1,568,000`). Training compact baselines for **`3,840,000` frames** (`1.57×` *more* frames / `3×` Phase-5 wall-clock) still yields `3.3%–18.3%` PointMaze CEM vs `v3.1`'s `70.0 ± 5.0%` (`Cube-Single` dormant $c_0$: `-0.737` to `+0.388` vs `+0.865`).
- **Unsupervised GT-Mask Attention Grounding (`T4A`):** With zero masks seen in training, `v3.1` achieves **`97.3%`** foreground attention precision (**`3,284.8×`** FG/BG density lift) on PointMaze-DAVIS, **`97.2%`** (`217.9×`) on Cube-Single, **`98.4%`** (`342.2×`) on Cube-Double, and **`99.6%`** (`274.7×`) on Scene-DAVIS (vs best baseline `AC-MTM` `3.3×–49.3×`).
- **Backbone Generality on Meta's `V-JEPA 2 ViT-L/16` (`1024D`, `N=5`, `T6`):** Zero hyperparameter changes: `v3.1` reaches **`71.0 ± 11.9%`** CEM / **`60.0 ± 11.7%`** GD on PointMaze-DAVIS (all baselines `2–22%`, $p_{\mathrm{rel}} \le 0.010$) and **`+0.678 ± 0.326`** dormant cube $R^2$ on Cube-Single-DAVIS.

### 2. Closed-Loop 3D Manipulation on Unseen DAVIS Videos (`T5B`, `N=5` Seeds, 250 / 250 / 240 Rollouts/Method)

| Method | Cube-Single SR | Cube-Double SR | Scene Overall SR | **Scene Mobile Cube SR** | Mobile Cube `p_rel` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| *GT-State Ceiling (`T5A`)* | `92.0%` | `86.0%` | `87.5%` | `91.7%` | — |
| **ViT-FCG-JEPA v3.1 (Ours)** | **13.2 ± 3.0%** | **10.0 ± 4.5%** | **49.2 ± 10.5%** | **38.3 ± 16.2%** | — |
| JEPA-Bisim | 4.4 ± 1.7% | 4.0 ± 4.0% | 47.5 ± 1.8% | 6.7 ± 10.9% | `p=0.017` |
| AC-MTM | 4.0 ± 2.5% | 3.2 ± 1.8% | 43.8 ± 6.4% | 3.3 ± 4.6% | `p=0.015` |
| CF-JEPA | 0.4 ± 0.9% | 2.4 ± 3.6% | 43.3 ± 7.7% | 10.0 ± 3.7% | `p=0.007` |
| DINO-WM (1.15M) | 0.8 ± 1.1% | 0.8 ± 1.8% | 15.0 ± 6.1% | 0.0 ± 0.0% | `p=0.006` |
| SIGReg | 0.8 ± 1.1% | 1.6 ± 2.6% | 2.5 ± 1.8% | 0.0 ± 0.0% | `p=0.006` |

### 3. Real-World Franka Panda Video (`lerobot/droid_100`: 100 Episodes, 47 Language Tasks, 5-Fold Episode-Disjoint CV)

| Method | 1-NN Retr. (cm ↓) | Retr. `p_rel` | Static XYZ R² | `k=5` ΔXYZ R² | `k=10` ΔXYZ R² | Ep-ID Acc ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ViT-FCG-JEPA v3.1 (Ours)** | **28.07 ± 1.99** | — | +0.039 ± 0.062 | -0.442 ± 0.162 | -0.373 ± 0.187 | 0.842 ± 0.058 |
| ViT-FCG-JEPA v3 | 29.48 ± 2.07 | `0.040` | +0.087 ± 0.111 | -0.182 ± 0.146 | -0.156 ± 0.153 | 0.796 ± 0.058 |
| CF-JEPA | 30.96 ± 3.21 | `0.042` | -0.042 ± 0.098 | +0.183 ± 0.137 | +0.199 ± 0.131 | 0.862 ± 0.072 |
| JEPA-Bisim | 31.82 ± 1.56 | `0.003` | -0.104 ± 0.109 | +0.066 ± 0.129 | +0.086 ± 0.122 | 0.807 ± 0.053 |
| AC-MTM | 30.94 ± 1.92 | `0.003` | -0.065 ± 0.053 | -0.921 ± 0.530 | -0.533 ± 0.339 | 0.713 ± 0.038 |
| Slow SVReg | 34.38 ± 2.63 | `0.0002` | -0.144 ± 0.107 | -0.020 ± 0.020 | -0.022 ± 0.021 | 0.906 ± 0.079 |
| SIGReg | 33.54 ± 3.73 | `0.003` | -0.225 ± 0.071 | -0.052 ± 0.018 | -0.053 ± 0.019 | 0.959 ± 0.044 |
| DINO-WM (1.15M) | 31.12 ± 3.95 | `0.054` | -0.003 ± 0.051 | -0.150 ± 0.099 | -0.054 ± 0.059 | 1.000 ± 0.000 |

*Null references:* Frozen DINOv2 PCA-64 retrieval = `30.98 cm` (`ep_id = 1.000`); random retrieval = `33.20 cm`; oracle GT-state `ep_id` floor = `0.414`; action-only dead reckoning `k=10 ΔXYZ R² = +0.789`.

---

## Quickstart & 1-Command Reproduction

Tested on **NVIDIA RTX 5090**, CUDA 12.8, Python 3.11, PyTorch 2.7.1. All SHA-256 verifications (`< 1s`), table rebuilds, and the 7-check integrity test suite run on CPU with zero downloads.

### Prerequisites (for Full GPU Reproduction Only)
- **Headless MuJoCo EGL:** `export MUJOCO_GL=egl` (set automatically by training scripts; requires EGL/OpenGL GPU drivers).
- **DAVIS-2017 Dataset:** Download [`DAVIS-2017-trainval-480p.zip`](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip) and place it at `/tmp/DAVIS-2017-trainval-480p.zip` (or override paths via `DAVIS_ZIP` / `DAVIS_ROOT` environment variables); `src/davis_loader.py` automatically extracts `224x224` JPEGs and generates strict disjoint `splits.json` on first run.
- **AV1 Decoding & Real-World Assets (`DROID-100` Stage C / `V-JEPA 2` Stage B):** Ensure `ffmpeg` with `libdav1d` is on `PATH` (used by `src/droid_real.py` to stream-decode `lerobot/droid_100`). Local cache paths default to `/tmp/vit_fcg_cache/vjepa2_vitl` and `/tmp/vit_fcg_cache/droid_100` and can be overridden via `VJEPA2_LOCAL_PATH` and `DROID_ROOT` environment variables (used consistently across `src/backbone.py`, `src/droid_real.py`, and `scripts/download_stage_bc_assets.py`).
- **HuggingFace Backbones:** `DINOv2` and `V-JEPA 2` load from local cache first and automatically download on fresh installs (pass `--offline` or set `HF_HUB_OFFLINE=1` for strictly offline environments).

```bash
git clone https://github.com/AgenticStew/vit-fcg-jepa.git
cd vit-fcg-jepa
pip install -r requirements.txt

# 1. Instant CPU verification of all 25 frozen JSON SHA-256 checksums & 7 integrity tests
python reproduce.py --verify-checksums
python tests/test_release_integrity.py

# 2. Instant CPU programmatic rebuild & printout of all audited tables
python reproduce.py --rebuild-tables
python reproduce.py --print-tables

# 3. GPU reproduction (requires MuJoCo EGL + DAVIS-2017 / DROID-100 assets)
python reproduce.py --preflight          # 4 pre-flight math unit tests (writes git-ignored *_repro.json)
python reproduce.py --stage a            # Stage A: 5-seed DINOv2 DAVIS shootout (v3, v3.1, baselines)
python reproduce.py --stage b            # Stage B: Official 19.85M DINO-WM & V-JEPA 2
python reproduce.py --stage c            # Stage C: Real-world DROID-100 5-fold CV
python reproduce.py --stage stress       # T1, T2, T3, T4, T5B, T6, T_COMPUTE
```

---

## Repository Structure

```text
vit-fcg-jepa/
├── LICENSE                       # MIT License (2026 Stewart Rose-Innes)
├── CITATION.cff                  # Machine-readable citation metadata
├── requirements.txt              # Verified Python/PyTorch/MuJoCo dependencies
├── reproduce.py                  # 1-command CLI (--verify-checksums, --rebuild-tables, --preflight, --stage)
├── paper/
│   ├── vit_fcg_jepa_paper.pdf    # Compiled camera-ready preprint PDF
│   ├── main.tex                  # Clean arXiv-ready LaTeX source
│   ├── tables.tex                # Programmatically generated LaTeX tables & inline macros
│   ├── references.bib            # Verified 2024–2026 BibTeX bibliography
│   ├── arxiv_source.tar.gz       # Ready-to-upload arXiv submission bundle
│   └── figures/                  # All 8 vector PDFs & 300-DPI PNGs (fig1..fig8)
├── src/                          # Core PyTorch modules (NullSinkPatchAdapter, ViT-FCG-JEPA v3.1, baselines, MPC, DROID)
├── scripts/                      # All audited Stage A/B/C and Stress-Test (T1–T6, T_COMPUTE) runners
├── results/                      # 25 frozen SHA-256-audited JSON logs + master_audited_tables.{json,md}
└── tests/
    └── test_release_integrity.py # 7-check CPU integrity suite (SHA-256, imports, params, P_perp, zero NaNs, paths, CLI)
```

---

## Honest Limitations, Negative Results & Scope Boundaries

We explicitly document every limitation and negative result in Section 7 of [`paper/vit_fcg_jepa_paper.pdf`](paper/vit_fcg_jepa_paper.pdf):

1. **Matched Planning Latency Disclosure:** Exact matched speedups vs `19.85M` Official DINO-WM are **`70.5×` CEM** and **`17.77×` GD** (`18.1×` for `v3`) on Phase-7 matched MPC (`96×4 = 384` CEM trajectories/replan). `T1` native `frameskip=5` Official DINO-WM uses a **`4×` larger CEM sample budget** (`256×6 = 1,536` trajectories/replan) and should never be cited as a matched-budget speedup without noting that budget difference.
2. **`v3` vs `v3.1` Trade-offs:** `v3.1`'s unwhitened 2-condition guard restores `k_nc = 14–19` on DAVIS and `16/16` on DROID (where `v3` collapsed to `0`) and improves Scene `button0`/`drawer`, Scene seed stability (`±0.020` vs `±0.142`), and DROID retrieval (`28.07 cm` vs `29.48 cm`), while trading `PointMaze` CEM-final (`52% → 41%`), `T2` 3-seed GD (`75% → 70%`), `Scene` `cube0` dormant $R^2$ (`+0.172 → -0.292`), `DROID` static XYZ (`+0.087 → +0.039`), and `DROID` open-loop $k=10$ $\Delta\mathrm{XYZ}$ (`-0.156 → -0.373`).
3. **Closed-Loop Manipulation Gap & `V_CRL` Negative Result:** Frozen-encoder BC still trails `T5A` GT-state ceilings (`92% / 86% / 87.5%`), Cube-Double vs `JEPA-Bisim` has paired $p=0.174$ (Welch $p=0.056$), and Gate-3 pure latent `V_CRL` visual-goal MPC failed (`0.0%` on Clean Cube-Single, `5.0%` on Clean Scene) because single-frame visual goals cannot encode multi-stage grasp-and-place subgoals without demonstrations.
4. **Zero-Shot OOD Boundaries (`T4B`):** Moving geometric discs in `ood_procedural_shapes` visually mimic the PointMaze sphere agent (dropping CEM to `20.0%`), and Cube-Single OOD `arm_xyz` shifts (`0.33` to `0.69` vs `0.84` to `0.94` for arm-only baselines) even as dormant cube $R^2$ remains `+0.744` to `+0.930`.
5. **Ablation Nuances (`T2`):** `no_kurtosis_all` is neutral-to-slightly-higher on PointMaze (`76.7%` vs `70.0%`) and `no_parseval_ync` trades slight ID score for worse cross-video leakage (`0.163 → 0.202`).
6. **`V-JEPA 2` Spatial Limit & Overhead (`T6`):** On `Cube-Single`, V-JEPA 2's coarser video patch representation yields borderline dormant cube $p$-values vs `AC-MTM` ($p_{\mathrm{rel}}=0.057$) and `JEPA-Bisim` ($p_{\mathrm{rel}}=0.070$), and $1024$D Stage-1/Parseval ops increase total Cube-Single training wall-clock to `870.5s`.
7. **Real-World `DROID-100` Open-Loop Rollouts:** `lerobot/droid_100` spans 100 episodes across **47 distinct language tasks** (NOT 47 distinct rooms) with uncalibrated camera extrinsics. Unmodified `v3.1` wins cross-episode pose retrieval (`28.07 cm`) but loses open-loop $k=5/10$ $\Delta\mathrm{XYZ}$ $R^2$ (`-0.442 / -0.373`) to `CF-JEPA` (`+0.183 / +0.199`) and `JEPA-Bisim` (`+0.066 / +0.086`). Fold-0 global diagnostic (`T_DROID_DIAG-A`) isolates the root cause: Stage 1.2's object partition assigns `obj_dim=14` to background parallax under shifting viewpoints; setting `obj_dim=0` recovers $k=10$ $\Delta\mathrm{XYZ}$ from `-0.412` to `-0.079` (matching `JEPA-Bisim -0.083`).

---

## Transparent AI-Assisted Research Note

Autonomous AI research and coding agents assisted with literature synthesis, mathematical auditing, PyTorch implementation, and multi-seed experiment orchestration under human direction and verification on a local NVIDIA RTX 5090 GPU. Every quantitative claim, $p$-value, SHA-256 hash, and figure in this repository is programmatically derived from the committed frozen JSON logs.

## Citation

```bibtex
@misc{roseinnes2026vitfcgjepa,
  title={ViT-FCG-JEPA: Unsupervised Causal-Geometric Amortization and Null-Sink Attention for Distractor-Invariant 3D ViT World Models},
  author={Rose-Innes, Stewart},
  year={2026},
  month={December},
  doi={10.5281/zenodo.25438233},
  howpublished={Zenodo DOI: 10.5281/zenodo.25438233},
  url={https://github.com/AgenticStew/vit-fcg-jepa}
}
```
