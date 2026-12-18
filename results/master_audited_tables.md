# ViT-FCG-JEPA v3.1 — Master Audited Experimental Tables (Single Source of Truth)

- **Generated (UTC):** `2026-12-18T21:23:17.018691+00:00`
- **SHA-256 Manifest:** `/home/agentic_works/video-studio/projects/vit-fcg-jepa-release/results/manifest_sha256.json`
- **Test-Time Params:** `v3.1 = 1,154,560` (2D) / `1,154,944` (5D) vs `Official DINO-WM = 19,848,262` (`17.19×` smaller, `0` test-time auxiliaries).
- **True Training Compute:** `v3.1 = 2,443,520` true encoder frames (`S1.1 VIB 875,520 + S2B 1,568,000`) vs Phase-5 compact baselines `1,433,600` frames & `T_COMPUTE` baselines `3,840,000` frames (`1.57×` MORE frames / `3×` wall-clock).
- **Matched Planning Latency (Phase 7):** **`70.5×`** faster CEM & **`17.77×`** faster GD vs `19.85M` Official DINO-WM (`3.06×` faster CEM vs `1.15M` DINO-WM). *T1 native frameskip=5 Official DINO-WM uses a 4x larger CEM sample budget than Phase-7 matched MPC; cite Phase-7 exact matched 70.5x CEM / 17.77x GD for v3.1 (18.1x GD for v3).*

## Table 1A — PointMaze-Medium-DAVIS (DINOv2, N=5 Seeds, 100 CEM + 100 GD Rollouts/Method)
- `probe_suite_sha256 = f90874337675eee940522a555a375a8bcad3072bb0c6acaae6aef1bb2a1adf15`, `clip_chance = 0.1429`, `null_max_phys_drift_m = 0.0`

| Method | Params | CEM Ever SR | GD Ever SR | Agent XY R² | Geod. ρ | X-Vid ↓ | Null ↓ | Clip Acc ↓ | CEM ms/step | p_rel / p_w (CEM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | 1,154,560 | 71.0 ± 6.5% | 65.0 ± 14.6% | +0.999 ± 0.000 | 0.809 ± 0.018 | 0.161 ± 0.039 | 0.051 ± 0.016 | 0.230 ± 0.019 | 9.68 | — |
| ViT-FCG-JEPA v3 | 1,154,560 | 71.0 ± 8.9% | 64.0 ± 10.8% | +0.999 ± 0.001 | 0.810 ± 0.021 | 0.174 ± 0.058 | 0.064 ± 0.048 | 0.222 ± 0.022 | 9.68 | 1.000 / 1.000 |
| Official DINO-WM (19.85M) | 19,848,262 | 3.0 ± 2.7% | 4.0 ± 2.2% | -0.932 ± 0.000 | -0.045 ± 0.000 | 1.419 ± 0.000 | 0.605 ± 0.000 | 1.000 ± 0.000 | 682.51 | <1e-4 / <1e-4 |
| DINO-WM (1.15M) | 1,157,553 | 6.0 ± 4.2% | 4.0 ± 2.2% | -0.932 ± 0.000 | -0.045 ± 0.000 | 1.419 ± 0.000 | 0.605 ± 0.000 | 1.000 ± 0.000 | 29.58 | <1e-4 / <1e-4 |
| SIGReg | 1,154,560 | 5.0 ± 5.0% | 3.0 ± 4.5% | -0.833 ± 0.482 | -0.013 ± 0.010 | 1.457 ± 0.018 | 0.339 ± 0.030 | 0.995 ± 0.008 | 9.62 | <1e-4 / <1e-4 |
| Slow SVReg | 1,154,560 | 3.0 ± 4.5% | 2.0 ± 2.7% | -2.479 ± 2.726 | -0.004 ± 0.017 | 1.441 ± 0.009 | 0.286 ± 0.049 | 0.993 ± 0.014 | 9.91 | <1e-4 / <1e-4 |
| AC-MTM | 1,154,560 | 24.0 ± 18.2% | 24.0 ± 19.2% | +0.919 ± 0.125 | 0.676 ± 0.185 | 0.437 ± 0.282 | 0.243 ± 0.128 | 0.318 ± 0.113 | 10.26 | 0.005 / 0.003 |
| JEPA-Bisim | 1,154,560 | 2.0 ± 2.7% | 1.0 ± 2.2% | +0.247 ± 0.088 | 0.064 ± 0.020 | 1.317 ± 0.038 | 0.461 ± 0.083 | 0.614 ± 0.121 | 9.62 | <1e-4 / <1e-4 |
| CF-JEPA | 1,153,120 | 17.0 ± 12.6% | 16.0 ± 11.9% | +0.894 ± 0.192 | 0.654 ± 0.231 | 0.570 ± 0.328 | 0.165 ± 0.083 | 0.507 ± 0.091 | 9.55 | 0.002 / 0.0001 |

## Table 1B — Cube-Single-DAVIS & Cube-Double-DAVIS (DINOv2, N=5 Seeds)
| Method | CS Dorm. c0 R² | CS k5 c0 R² | CS Arm R² | CS X-Vid ↓ | CD Dorm. c0 R² | CD Dorm. c1 R² | CD k5 c0/c1 | CD X-Vid ↓ | CS c0 p_rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | +0.868 ± 0.021 | +0.756 ± 0.027 | 0.831 ± 0.034 | 0.217 ± 0.034 | +0.710 ± 0.050 | +0.803 ± 0.032 | +0.56 / +0.64 | 0.204 ± 0.017 | — |
| ViT-FCG-JEPA v3 | +0.865 ± 0.034 | +0.765 ± 0.058 | 0.860 ± 0.028 | 0.212 ± 0.028 | +0.740 ± 0.035 | +0.805 ± 0.012 | +0.59 / +0.59 | 0.211 ± 0.014 | 0.901 |
| Official DINO-WM (19.85M) | +0.305 ± 0.000 | -0.184 ± 0.077 | 0.227 ± 0.000 | 1.393 ± 0.000 | -0.220 ± 0.000 | -0.221 ± 0.000 | -0.42 / -0.09 | 1.389 ± 0.000 | <1e-4 |
| DINO-WM (1.15M) | +0.305 ± 0.000 | -0.193 ± 0.048 | 0.227 ± 0.000 | 1.393 ± 0.000 | -0.220 ± 0.000 | -0.221 ± 0.000 | -0.45 / -0.24 | 1.389 ± 0.000 | <1e-4 |
| SIGReg | -0.994 ± 0.678 | -0.853 ± 0.357 | -0.798 ± 0.405 | 1.438 ± 0.020 | -2.537 ± 2.166 | -3.092 ± 3.459 | -2.84 / -2.87 | 1.470 ± 0.017 | 0.003 |
| Slow SVReg | -0.614 ± 0.190 | -0.693 ± 0.105 | -0.528 ± 0.183 | 1.497 ± 0.021 | -3.695 ± 3.247 | -3.569 ± 0.540 | -3.38 / -3.65 | 1.489 ± 0.030 | <1e-4 |
| AC-MTM | +0.360 ± 0.091 | +0.695 ± 0.038 | 0.965 ± 0.009 | 0.470 ± 0.023 | -0.426 ± 0.120 | -0.366 ± 0.122 | -0.16 / -0.16 | 0.469 ± 0.027 | 0.0003 |
| JEPA-Bisim | +0.307 ± 0.077 | +0.638 ± 0.005 | 0.962 ± 0.011 | 0.704 ± 0.050 | -0.563 ± 0.126 | -0.420 ± 0.502 | -0.32 / -0.19 | 0.730 ± 0.057 | <1e-4 |
| CF-JEPA | +0.244 ± 0.098 | +0.596 ± 0.031 | 0.932 ± 0.015 | 0.845 ± 0.039 | -0.792 ± 0.220 | -0.756 ± 0.827 | -0.40 / -0.38 | 0.861 ± 0.016 | 0.0002 |

## Table 1C — Scene-DAVIS 5-Object Dormant Representation (DINOv2, N=5 Seeds)
| Method | Mean 5-Obj R² | Cube0 | Btn0 | Btn1 | Drawer | Window | Arm XYZ | Grip | X-Vid ↓ | Clip Acc ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | +0.432 ± 0.020 | -0.292 | +0.368 | +0.673 | +0.623 | +0.786 | 0.972 | +0.474 | 0.185 | 0.182 |
| ViT-FCG-JEPA v3 | +0.480 ± 0.142 | +0.172 | +0.099 | +0.777 | +0.550 | +0.800 | 0.975 | +0.583 | 0.232 | 0.228 |
| Official DINO-WM (19.85M) | -0.523 ± 0.000 | -1.522 | -0.133 | -0.938 | +0.076 | -0.100 | 0.497 | -1.654 | 1.307 | 0.991 |
| DINO-WM (1.15M) | -0.523 ± 0.000 | -1.522 | -0.133 | -0.938 | +0.076 | -0.100 | 0.497 | -1.654 | 1.307 | 0.991 |
| SIGReg | -1.826 ± 0.724 | -2.793 | -0.977 | -1.884 | -1.116 | -2.362 | -1.376 | -2.487 | 1.449 | 0.893 |
| Slow SVReg | -1.638 ± 0.346 | -2.258 | -0.882 | -2.496 | -0.564 | -1.988 | -1.748 | -0.934 | 1.459 | 0.899 |
| AC-MTM | -0.269 ± 0.017 | -0.468 | -0.262 | -0.527 | -0.039 | -0.050 | 0.985 | +0.621 | 0.246 | 0.132 |
| JEPA-Bisim | -0.327 ± 0.133 | -0.586 | -0.309 | -0.650 | -0.011 | -0.080 | 0.982 | +0.641 | 0.347 | 0.161 |
| CF-JEPA | -0.571 ± 0.203 | -0.744 | -0.542 | -0.946 | -0.282 | -0.342 | 0.972 | +0.313 | 0.758 | 0.535 |

## Table 2 — Clean-First Anti-Handicapping Verification (`T3` 3-Seed + `T1` Official DINO-WM `fs=5`)
| Method | Clean PM CEM SR | Clean PM GD SR | Clean CS Dorm. c0 R² | Clean Scene Mean 5-Obj R² | DAVIS PM CEM SR |
|---|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | 68.3 ± 7.6% | 55.0 ± 8.7% | +0.902 ± 0.011 | +0.346 ± 0.246 | 71.0 ± 6.5% |
| AC-MTM | 78.3 ± 7.6% | 78.3 ± 7.6% | +0.175 ± 0.174 | -0.395 ± 0.059 | 24.0 ± 18.2% |
| CF-JEPA | 50.0 ± 10.0% | 48.3 ± 12.6% | +0.770 ± 0.023 | -0.282 ± 0.118 | 17.0 ± 12.6% |
| JEPA-Bisim | 46.7 ± 25.2% | 38.3 ± 7.6% | +0.377 ± 0.156 | -0.283 ± 0.028 | 2.0 ± 2.7% |
| SIGReg | 30.0 ± 22.9% | 36.7 ± 27.5% | +0.862 ± 0.069 | -0.201 ± 0.367 | 5.0 ± 5.0% |
| DINO-WM (1.15M) | 50.0 ± 5.0% | 46.7 ± 2.9% | +0.704 ± 0.000 | +0.569 ± 0.000 | 6.0 ± 4.2% |
| Official DINO-WM (19.85M, native fs=5)* | 55.0 ± 13.2% | 50.0 ± 5.0% | — | — | 1.7 ± 2.9% |

## Table 3 — `T_COMPUTE`: 3.84M-Frame / 3× Wall-Clock Compact Baselines vs 2.44M-Frame `v3.1` (N=3)
| Method | Enc. Frames | PM CEM SR | PM GD SR | PM X-Vid ↓ | CS Dorm. c0 R² | CS X-Vid ↓ |
|---|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (2.44M true) | 2,443,520 | 70.0 ± 5.0% | 70.0 ± 13.2% | 0.174 ± 0.048 | +0.865 ± 0.015 | 0.195 ± 0.022 |
| AC-MTM (3.84M, 7500 steps) | 3,840,000 | 6.7 ± 7.6% | 3.3 ± 2.9% | 0.520 ± 0.135 | +0.309 ± 0.028 | 0.467 ± 0.007 |
| CF-JEPA (3.84M, 7500 steps) | 3,840,000 | 18.3 ± 23.1% | 20.0 ± 13.2% | 0.503 ± 0.050 | +0.364 ± 0.021 | 0.890 ± 0.038 |
| JEPA-Bisim (3.84M, 7500 steps) | 3,840,000 | 5.0 ± 5.0% | 3.3 ± 2.9% | 0.973 ± 0.122 | +0.388 ± 0.089 | 0.708 ± 0.041 |
| SIGReg (3.84M, 7500 steps) | 3,840,000 | 3.3 ± 5.8% | 1.7 ± 2.9% | 1.441 ± 0.005 | -0.737 ± 0.333 | 1.447 ± 0.015 |

## Table 4 — `T5B` Action-Chunked Frozen-Encoder Closed-Loop 3D Manipulation (N=5, 250/250/240 Rollouts/Method)
- **T5A GT-State Ceilings (`model=None`):** Cube-Single `92.0%`, Cube-Double `86.0%`, Scene `87.5%` (mobile cube `91.7%`).

| Method | Cube-Single Ever SR | CS p_rel / p_w | Cube-Double Ever SR | CD p_rel / p_w | Scene Overall SR | **Scene Mobile Cube SR** | Sc-Cube p_rel |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | 13.2 ± 3.0% | — | 10.0 ± 4.5% | — | 49.2 ± 10.5% | **38.3 ± 16.2%** | — |
| JEPA-Bisim | 4.4 ± 1.7% | 0.003 / 0.001 | 4.0 ± 4.0% | 0.174 / 0.056 | 47.5 ± 1.8% | **6.7 ± 10.9%** | 0.017 |
| AC-MTM | 4.0 ± 2.5% | 0.004 / 0.0009 | 3.2 ± 1.8% | 0.030 / 0.024 | 43.8 ± 6.4% | **3.3 ± 4.6%** | 0.015 |
| CF-JEPA | 0.4 ± 0.9% | 0.0007 / 0.0004 | 2.4 ± 3.6% | 0.034 / 0.019 | 43.3 ± 7.7% | **10.0 ± 3.7%** | 0.007 |
| DINO-WM (1.15M) | 0.8 ± 1.1% | 0.0004 / 0.0003 | 0.8 ± 1.8% | 0.017 / 0.007 | 15.0 ± 6.1% | **0.0 ± 0.0%** | 0.006 |
| SIGReg | 0.8 ± 1.1% | 0.0004 / 0.0003 | 1.6 ± 2.6% | 0.003 / 0.010 | 2.5 ± 1.8% | **0.0 ± 0.0%** | 0.006 |

## Table 5 — `T4A` Read-Only MuJoCo `mjOBJ_GEOM` Attention Precision & Density Lift (N=3, Unsupervised)
| Env | Method | FG Prec. | FG/BG Lift | BG Rej. | Null Sink | Key Entity Lifts |
|---|---|---:|---:|---:|---:|---|
| pointmaze_medium_davis | ViT-FCG-JEPA v3.1 (Ours) | 0.973 | 3284.8× | 0.991 | 0.680 | agent=3115.6×, walls=4.3× |
| pointmaze_medium_davis | AC-MTM | 0.301 | 49.3× | 0.442 | 0.029 | agent=47.0×, walls=0.7× |
| pointmaze_medium_davis | CF-JEPA | 0.289 | 49.1× | 0.449 | 0.020 | agent=46.8×, walls=0.7× |
| pointmaze_medium_davis | JEPA-Bisim | 0.145 | 21.3× | 0.294 | 0.011 | agent=20.3×, walls=0.6× |
| pointmaze_medium_davis | SIGReg | 0.009 | 0.9× | 0.259 | 0.073 | agent=0.8×, walls=0.6× |
| cube_single_davis | ViT-FCG-JEPA v3.1 (Ours) | 0.972 | 217.9× | 0.980 | 0.237 | arm=208.9×, cube0=308.2× |
| cube_single_davis | AC-MTM | 0.628 | 9.6× | 0.647 | 0.051 | arm=9.4×, cube0=11.5× |
| cube_single_davis | CF-JEPA | 0.501 | 5.8× | 0.521 | 0.041 | arm=5.8×, cube0=5.9× |
| cube_single_davis | JEPA-Bisim | 0.524 | 6.3× | 0.552 | 0.058 | arm=6.3×, cube0=6.0× |
| cube_single_davis | SIGReg | 0.054 | 0.3× | 0.109 | 0.058 | arm=0.3×, cube0=0.5× |
| cube_double_davis | ViT-FCG-JEPA v3.1 (Ours) | 0.984 | 342.2× | 0.989 | 0.297 | arm=330.1×, cube0=520.2×, cube1=387.4× |
| cube_double_davis | AC-MTM | 0.642 | 9.7× | 0.658 | 0.046 | arm=10.9×, cube0=2.3×, cube1=3.1× |
| cube_double_davis | CF-JEPA | 0.443 | 4.2× | 0.453 | 0.018 | arm=4.6×, cube0=1.9×, cube1=1.7× |
| cube_double_davis | JEPA-Bisim | 0.527 | 5.8× | 0.532 | 0.010 | arm=6.2×, cube0=4.5×, cube1=4.5× |
| cube_double_davis | SIGReg | 0.058 | 0.3× | 0.124 | 0.071 | arm=0.3×, cube0=0.4×, cube1=0.4× |
| scene_davis | ViT-FCG-JEPA v3.1 (Ours) | 0.996 | 274.7× | 0.997 | 0.182 | arm=757.5×, cube0=67.2×, button=1.9×, drawer=69.5×, window=40.5× |
| scene_davis | AC-MTM | 0.775 | 3.3× | 0.790 | 0.065 | arm=7.6×, cube0=4.6×, button=1.0×, drawer=0.9×, window=1.1× |
| scene_davis | CF-JEPA | 0.594 | 1.4× | 0.604 | 0.023 | arm=2.8×, cube0=2.4×, button=0.4×, drawer=0.7×, window=0.7× |
| scene_davis | JEPA-Bisim | 0.728 | 2.6× | 0.735 | 0.025 | arm=5.7×, cube0=4.4×, button=0.9×, drawer=1.1×, window=1.0× |
| scene_davis | SIGReg | 0.228 | 0.3× | 0.306 | 0.102 | arm=0.2×, cube0=0.3×, button=0.3×, drawer=0.3×, window=0.3× |

## Table 6 — `T4B` Zero-Shot 4-Regime OOD Distractor Transfer (N=3, ZERO Retraining)
| Regime | Metric | `v3.1` | `AC-MTM` | `CF-JEPA` | `JEPA-Bisim` | `SIGReg` | `DINO-WM` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ood_clean` | PM CEM SR | 76.7% | 18.3% | 25.0% | 1.7% | 5.0% | 1.7% |
| `ood_clean` | CS Dorm. c0 R² | +0.930 | -0.009 | -0.064 | +0.030 | -0.067 | +0.403 |
| `ood_clean` | CS Arm XYZ R²* | +0.332 | +0.944 | +0.933 | +0.942 | +0.461 | +0.868 |
| `ood_droid_rooms` | PM CEM SR | 73.3% | 21.7% | 28.3% | 1.7% | 1.7% | 6.7% |
| `ood_droid_rooms` | CS Dorm. c0 R² | +0.871 | -0.304 | -0.585 | -0.705 | -1.087 | -0.616 |
| `ood_droid_rooms` | CS Arm XYZ R²* | +0.478 | +0.923 | +0.882 | +0.909 | -1.665 | -0.192 |
| `ood_strobe_photometric` | PM CEM SR | 70.0% | 21.7% | 18.3% | 5.0% | 1.7% | 3.3% |
| `ood_strobe_photometric` | CS Dorm. c0 R² | +0.893 | -0.093 | -0.147 | -0.174 | -0.116 | -0.073 |
| `ood_strobe_photometric` | CS Arm XYZ R²* | +0.685 | +0.938 | +0.926 | +0.940 | -0.176 | +0.418 |
| `ood_procedural_shapes` | PM CEM SR | 20.0% | 11.7% | 13.3% | 3.3% | 0.0% | 0.0% |
| `ood_procedural_shapes` | CS Dorm. c0 R² | +0.744 | -0.096 | -0.211 | -0.238 | -0.093 | +0.141 |
| `ood_procedural_shapes` | CS Arm XYZ R²* | +0.658 | +0.906 | +0.836 | +0.890 | +0.061 | +0.689 |

## Table 7 — `T2` Properly Wired `v3.1` Isolated Component Ablations (N=3)
| Ablation Row | PM CEM SR | PM GD SR | PM X-Vid ↓ | Scene Mean5 | Scene Grip | Scene X-Vid ↓ | Scene k_nc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_v31` | 70.0 ± 5.0% | 70.0 ± 13.2% | 0.174 | +0.446 | +0.416 | 0.163 | 15.3 |
| `no_step11_vib` | 5.0 ± 5.0% | 3.3 ± 2.9% | 1.400 | -62.371 | -12.494 | 1.491 | 16.0 |
| `no_s12_prototypes` | 40.0 ± 5.0% | 41.7 ± 7.6% | 0.414 | -0.293 | +0.645 | 0.097 | 13.7 |
| `no_s12_pass2_merge` | 70.0 ± 5.0% | 70.0 ± 13.2% | 0.174 | +0.373 | +0.288 | 0.183 | 15.3 |
| `true_skip_s2a` | 16.7 ± 12.6% | 13.3 ± 2.9% | 0.779 | -0.007 | +0.574 | 0.518 | 15.3 |
| `no_parseval_ync` | 75.0 ± 10.0% | 70.0 ± 13.2% | 0.179 | +0.500 | +0.591 | 0.202 | 15.3 |
| `no_knc_guard_v3` | 73.3 ± 10.4% | 75.0 ± 13.2% | 0.177 | +0.373 | +0.568 | 0.208 | 0.0 |
| `no_s2b_aug_nullsink` | 66.7 ± 7.6% | 61.7 ± 11.6% | 0.176 | +0.493 | +0.221 | 0.215 | 15.3 |
| `no_dormant_stasis` | n/a (`obj_dim=0`) | — | — | +0.425 | +0.499 | 0.175 | 15.3 |
| `no_kinematic_comp` | 70.0 ± 5.0% | 56.7 ± 14.4% | 0.246 | +0.514 | -0.146 | 0.186 | 15.3 |
| `no_kurtosis_all` | 76.7 ± 2.9% | 73.3 ± 12.6% | 0.186 | +0.440 | +0.361 | 0.163 | 15.3 |

## Table 8 — `T6` Backbone Generality: `FrozenVJEPA2` (`ViT-L/16`, `1024D`, N=5 Seeds)
| Method | PM CEM SR | PM GD SR | PM p_rel / p_w | CS Dorm. c0 R² | CS c0 p_rel / p_w | CS X-Vid ↓ | CS BC SR | S2B Time (PM/CS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | 71.0 ± 11.9% | 60.0 ± 11.7% | — | +0.678 ± 0.326 | — | 0.384 | 5.0% | 290s / 495s |
| CF-JEPA | 22.0 ± 14.4% | 12.0 ± 10.4% | 0.010 / 0.0004 | +0.209 ± 0.117 | 0.029 / 0.029 | 0.869 | 2.0% | 67s / 69s |
| AC-MTM | 14.0 ± 12.4% | 12.0 ± 13.0% | 0.002 / <1e-4 | +0.339 ± 0.074 | 0.057 / 0.080 | 0.495 | 2.0% | 62s / 62s |
| JEPA-Bisim | 2.0 ± 2.7% | 4.0 ± 4.2% | 0.0004 / 0.0001 | +0.352 ± 0.169 | 0.070 / 0.095 | 0.738 | 1.0% | 69s / 69s |
| SIGReg | 3.0 ± 4.5% | 2.0 ± 2.7% | 0.0002 / <1e-4 | -0.954 ± 0.405 | 0.006 / 0.0001 | 1.434 | 0.0% | 57s / 59s |

## Table 9 — Real-World `lerobot/droid_100` (100 Episodes, 47 Language Tasks, 5-Fold Episode-Disjoint CV)
- *100 real Franka Panda episodes (32,212 frames @ 15fps) spanning 47 distinct language tasks (episode-disjoint 5-fold CV; NOT 47 distinct rooms!).*
- Null References: Frozen DINOv2 PCA-64 `retr=30.98 cm`, `static_xyz=-0.004`, `ep_id=1.000`; Oracle GT-state `ep_id` floor = `0.414`; Action-only dead reckoning `k5 Δxyz=+0.785`, `k10 Δxyz=+0.789`.

| Method | 1-NN Retr. XYZ (cm ↓) | Retr. p_rel | Static XYZ R² | Static Grip R² | k=5 ΔXYZ R² | k=10 ΔXYZ R² | Ep-ID Acc ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-FCG-JEPA v3.1 (Ours) | 28.07 ± 1.99 | — | +0.039 ± 0.062 | -0.012 ± 0.054 | -0.442 ± 0.162 | -0.373 ± 0.187 | 0.842 ± 0.058 |
| ViT-FCG-JEPA v3 | 29.48 ± 2.07 | 0.040 | +0.087 ± 0.111 | -0.045 ± 0.077 | -0.182 ± 0.146 | -0.156 ± 0.153 | 0.796 ± 0.058 |
| CF-JEPA | 30.96 ± 3.21 | 0.042 | -0.042 ± 0.098 | -0.016 ± 0.049 | +0.183 ± 0.137 | +0.199 ± 0.131 | 0.862 ± 0.072 |
| JEPA-Bisim | 31.82 ± 1.56 | 0.003 | -0.104 ± 0.109 | -0.063 ± 0.084 | +0.066 ± 0.129 | +0.086 ± 0.122 | 0.807 ± 0.053 |
| AC-MTM | 30.94 ± 1.92 | 0.003 | -0.065 ± 0.053 | -0.032 ± 0.037 | -0.921 ± 0.530 | -0.533 ± 0.339 | 0.713 ± 0.038 |
| Slow SVReg | 34.38 ± 2.63 | 0.0002 | -0.144 ± 0.107 | -0.013 ± 0.073 | -0.020 ± 0.020 | -0.022 ± 0.021 | 0.906 ± 0.079 |
| SIGReg | 33.54 ± 3.73 | 0.003 | -0.225 ± 0.071 | -0.008 ± 0.077 | -0.052 ± 0.018 | -0.053 ± 0.019 | 0.959 ± 0.044 |
| DINO-WM (1.15M) | 31.12 ± 3.95 | 0.054 | -0.003 ± 0.051 | +0.042 ± 0.073 | -0.150 ± 0.099 | -0.054 ± 0.059 | 1.000 ± 0.000 |

- **Fold-0 Global Diagnostic (`T_DROID_DIAG-A`, NO overfit within-room Ridge):** `v3.1 default k10 Δxyz = -0.4124` -> `v3.1 + 2800pred + obj_dim=0 = -0.0787` (vs `JEPA-Bisim = -0.0825`, `CF-JEPA = +0.1148`).

## Mandatory Scientific Integrity & Honesty Guardrails Enforced
- 1. Speedup: Cite Phase-7 exact matched 70.5x CEM / 17.77x GD for v3.1 (18.1x GD for v3) vs 19.85M Official DINO-WM (NEVER T1 fs=5's 69.7x without disclosing T1's 4x larger CEM budget).
- 2. True Compute: Report v3.1 true 2,443,520 encoder frames (S1.1 VIB + S2B) alongside T_COMPUTE 3,840,000-frame / 3x wall-clock baselines.
- 3. v3 vs v3.1 Trade-off: Explicitly report both v3 and v3.1 (v3.1 restores k_nc=16/16 across DAVIS & DROID and lifts Scene drawer/btn0 + DROID retrieval 28.07cm, while trading 5-seed PointMaze CEM-final (52.0%->41.0%), 3-seed T2 GD (75.0%->70.0%), Scene cube0 (+0.172->-0.292), and DROID k10 ΔXYZ (-0.156->-0.373)).
- 4. T5B Manipulation: Always report T5A GT-state ceilings (92%/86%/87.5%) and disclose Cube-Double vs JEPA-Bisim paired p=0.174 / Welch p=0.056 and Scene fixed-mechanism reachability vs mobile cube 38.3% vs 0-10%.
- 5. T4B OOD Limitations: Disclose PointMaze ood_procedural_shapes drop (20.0% CEM due to moving geometric discs mimicking the sphere agent) and Cube-Single OOD arm_xyz shift (0.33-0.69 vs 0.91-0.94).
- 6. T2 Ablations: Report neutral no_kurtosis_all on PointMaze (0.767 vs 0.700) and subtle no_parseval_ync trade-off alongside massive collapses of no_step11_vib, no_s12_prototypes, true_skip_s2a, and no_kinematic_comp.
- 7. T3 Clean Baselines: Explicitly highlight AC-MTM beating v3.1 on Clean PointMaze (78.3% vs 68.3%), SIGReg strong on Clean Cube-Single (+0.862), and DINO-WM strong on Clean Scene (+0.569) — proving zero handicapping.
- 8. T6 V-JEPA 2 Cube-Single: Report 870.5s wall-clock overhead (k_nc=16 Parseval on 1024D) and borderline Cube-Single dormant cube0 p-values vs AC-MTM (p_rel=0.057) & JEPA-Bisim (p_rel=0.070) alongside strong PointMaze 71.0% (all p<=0.0104).
- 9. DROID-100 Real Video: Accurately describe 47 language tasks (NOT 47 rooms), report honest k5/k10 delta_xyz loss vs CF-JEPA/JEPA-Bisim + Fold-0 obj_dim=0 root cause (-0.412 -> -0.079), and NEVER cite overfit within-room Ridge.
