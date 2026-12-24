# R7 numerical results

*Depth Estimation with Monocular Prior for Tri-Camera Active Stereo Matching*

[Dataset splits](../../README.md#dataset-splits) · [Split CSV](dataset_splits.csv) · [Download the Excel workbook](TCAStereo_R7.xlsx) · [KITTI](#kitti-local-validation) · [SPECK3D](#speck3d-held-out-test) · [Scenes](#paired-scene-comparison)

The CSV files preserve the precision of the reported tables. The `_sd` columns contain the displayed standard deviations. Percentages use a 0–100 scale. Empty cells follow the dashes in the printed tables. [protocol.json](protocol.json) records the settings in Sections 3.4–4.6. [summary.json](summary.json) contains calculations from the displayed values.

```powershell
python -m pip install -r baselines/requirements.txt
python -m scripts.verify_r7
```

Run from the repository root. The [verification script](../../scripts/verify_r7.py) uses NumPy and the standard library. It checks table sizes, split totals, rounding of weighted means, cross-table values, control contrasts, attenuation and bootstrap intervals. Add `--output out/summary.json` to save a new report.

| Paper | File | How to read it |
| --- | --- | --- |
| Table 1, p. 16 | [Reference differences](01_reference.csv) | MAE, RMSE and 95th percentile of absolute disparity differences, in pixels |
| Table 2, p. 16 | [Sensitivity bands and reference replacement](02_sensitivity.csv) | Coverage of jointly valid pixels in each RMS band. The final two rows score the same 200 frames |
| Table 3, p. 17 | [SGM screening](03_screening.csv) | 3,230 retained pairs with projected reference, 288 rejected with independent reference. The composite weights the two group means by pair count |
| Table 4, p. 19 | [SceneFlow](04_sceneflow.csv) | Error, time per pair and [parameter counting conventions](parameter_scope.csv) |
| Table 5, p. 20 | [Local KITTI validation](05_kitti.csv) | 2012 Bad3 and AvgErr, 2015 D1-fg and D1-all. `noc` denotes non-occluded pixels |
| Table 6, p. 21 | [SPECK3D](06_speck3d.csv) | Five-run summary with pixel pooling within runs |
| Table 7, p. 22 | [Paired scene differences](07_scene_deltas.csv) | S01–S21 in paper order. Each value is TCAStereo minus Selective-IGEV after averaging runs for that scene |
| Table 8, p. 22 | [Zero-shot transfer](08_zero_shot.csv) | SceneFlow training, Middlebury at half resolution and ETH3D at native resolution |
| Table 9(a), p. 25 | [SPECK3D configurations](09a_reference.csv) | A is the separately trained stereo configuration. E is the full configuration |
| Table 9(b,c), p. 25 | [Camera and gate controls](09bc_controls.csv) | Panel b covers the original rig. Panel c uses separate synchronized captures and the common visible region |
| Table 10, p. 26 | [Module combinations](10_modules.csv) | SceneFlow configuration labels and reported measurements. A value of 1 marks each checked column |
| Table 11, p. 26 | [Prior configurations](11_backbones.csv) | SceneFlow totals for the reported configurations using selected components of each prior |
| Table 12, p. 27 | [RGB attenuation](12_attenuation.csv) | Uniform multiplication of RGB intensities, with IR inputs fixed. The reference is A in Table 9(a) |
| Figure 12, p. 28 | [Inference iterations](fig12_iterations.csv) | Eight SceneFlow points from the figure plotting data, 22 training iterations. Times are in seconds |

Page numbers refer to the submitted manuscript. The [PDF check](../../scripts/r7_pdf.py) compares Section 4.1 and the numerical entries in Tables 1–12, preserving printed precision and the signs of scene differences. For the 125-page submission it checks both manuscript copies, the parameter definitions on response pp. 2–3 and the [two response tables](SCENES.md). It also accepts the 35-page standalone R7 manuscript, where Table 4 starts on p. 18.

```powershell
python -m pip install pypdf==6.21.4
python -m scripts.verify_r7 --paper "path/to/PR-D-26-02417_R7.pdf"
python -m scripts.verify_r7 --paper "path/to/paper_R7.pdf"
```

## Parameter counts and reference geometry

Table 4 gives **46.10 M total** for TCAStereo ViT-L, comprising 17.05 M trainable and 29.05 M frozen parameters. The frozen count includes stereo and prior layers. The entries for DEFOM-Stereo (47.30 M) and MonSter (53.38 M) refer to trainable parameters. The [scope CSV](parameter_scope.csv) separates these conventions. For the prior contribution, the response counts retained ViT layers that execute at inference. See the [active ViT breakdown](../reference_impl/README.md#active-vit-parameters) and [model profiles](../reference_impl/README.md) for per-module counts and forward operations measured with the public code.

The [reference scan guide](REFERENCE.md) connects the marker fit and two-view projection to Tables 1–3, including the 36 perturbations, reference replacement and SGM screening.

## KITTI local validation

Use the [validation manifest and scoring commands](KITTI.md) to compute the four metrics per year on a local set of predictions.

[Table 5, p. 20](05_kitti.csv) uses the local validation split of each labeled training set. Section 4.1 uses **seed 42** for these partitions. The reference training runs use **seeds 0–4** and their final checkpoints. Tables 5 and 6 report mean ± SD for accuracy. Inference time includes stereo matching and, when used, online prior extraction and geometric alignment.

### KITTI-2012

Of the 194 labeled pairs, 155 are for training and 39 for local validation. Bad3.0 is a percentage and AvgErr is in pixels. Noc denotes non-occluded pixels.

| Method | Noc Bad3.0 (%) | Noc AvgErr (px) | All Bad3.0 (%) | All AvgErr (px) |
| --- | ---: | ---: | ---: | ---: |
| MoCha-Stereo | 1.06 ± 0.01 | 0.42 ± 0.01 | 1.36 ± 0.01 | 0.43 ± 0.01 |
| CREStereo | 1.14 ± 0.02 | 0.43 ± 0.01 | 1.46 ± 0.02 | 0.46 ± 0.01 |
| MCStereo | 1.04 ± 0.02 | 0.40 ± 0.01 | 1.34 ± 0.01 | 0.43 ± 0.01 |
| IGEV++ | 1.04 ± 0.01 | 0.41 ± 0.01 | 1.36 ± 0.01 | 0.43 ± 0.02 |
| Selective-IGEV | 1.07 ± 0.02 | 0.39 ± 0.00 | 1.38 ± 0.02 | 0.41 ± 0.01 |
| ViTAStereo | 0.93 ± 0.01 | 0.37 ± 0.01 | 1.16 ± 0.01 | 0.39 ± 0.01 |
| MonSter | 0.84 ± 0.01 | – | 1.09 ± 0.01 | – |
| DEFOM-Stereo | 0.94 ± 0.01 | 0.34 ± 0.01 | 1.18 ± 0.01 | 0.38 ± 0.01 |
| TCAStereo | 0.85 ± 0.01 | 0.33 ± 0.01 | 1.11 ± 0.01 | 0.36 ± 0.01 |

### KITTI-2015

Of the 200 labeled pairs, 160 are for training and 40 for local validation. D1-fg and D1-all are percentages. The last column reproduces the single time per method reported across the two KITTI panels in Table 5.

| Method | Noc D1-fg (%) | Noc D1-all (%) | All D1-fg (%) | All D1-all (%) | Table 5 time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MoCha-Stereo | 2.42 ± 0.02 | 1.44 ± 0.01 | 2.43 ± 0.02 | 1.53 ± 0.01 | 0.415 |
| CREStereo | 2.60 ± 0.03 | 1.54 ± 0.01 | 2.86 ± 0.03 | 1.69 ± 0.02 | 0.434 |
| MCStereo | 2.55 ± 0.03 | 1.46 ± 0.01 | 2.51 ± 0.02 | 1.55 ± 0.01 | 0.247 |
| IGEV++ | 2.54 ± 0.02 | 1.42 ± 0.01 | 2.54 ± 0.03 | 1.51 ± 0.01 | 0.257 |
| Selective-IGEV | 2.55 ± 0.03 | 1.44 ± 0.01 | 2.61 ± 0.02 | 1.55 ± 0.02 | 0.263 |
| ViTAStereo | 2.90 ± 0.03 | 1.41 ± 0.01 | 2.99 ± 0.03 | 1.50 ± 0.01 | – |
| MonSter | – | 1.33 ± 0.00 | – | 1.41 ± 0.00 | 0.405 |
| DEFOM-Stereo | 2.24 ± 0.02 | 1.33 ± 0.00 | 2.23 ± 0.02 | 1.41 ± 0.01 | 0.275 |
| TCAStereo | 2.20 ± 0.02 | 1.33 ± 0.01 | 2.21 ± 0.01 | 1.41 ± 0.00 | 0.365 |

## SPECK3D held-out test

[Table 6, p. 21](06_speck3d.csv) scores 3,230 retained stereo pairs from 21 scenes held out for final evaluation. Training uses 22,818 pairs from 175 other scenes. [Table 3](03_screening.csv) reports screening of 3,518 candidates, with 288 rejected (8.19%). The [split CSV](dataset_splits.csv) counts retained test pairs.

| Method | EPE (px) | >1 px (%) | >2 px (%) | >3 px (%) | B-EPE (px) | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MoCha-Stereo | 0.61 ± 0.00 | 6.41 ± 0.02 | 2.13 ± 0.01 | 1.14 ± 0.00 | 1.36 ± 0.03 | 0.368 |
| Selective-IGEV | 0.56 ± 0.00 | 6.16 ± 0.03 | 1.96 ± 0.01 | 1.05 ± 0.01 | 1.28 ± 0.03 | 0.222 |
| DLNR | 0.62 ± 0.01 | 6.25 ± 0.04 | 1.95 ± 0.02 | 1.04 ± 0.01 | 1.41 ± 0.04 | 0.172 |
| MonSter | 0.67 ± 0.01 | 8.73 ± 0.06 | 3.02 ± 0.02 | 1.73 ± 0.01 | 1.54 ± 0.04 | 0.307 |
| IGEV++ | 0.65 ± 0.00 | 6.92 ± 0.03 | 2.48 ± 0.01 | 1.20 ± 0.00 | 1.46 ± 0.03 | 0.209 |
| DEFOM-Stereo | 0.69 ± 0.01 | 8.81 ± 0.05 | 3.09 ± 0.02 | 1.78 ± 0.01 | 1.59 ± 0.05 | 0.233 |
| TCAStereo | 0.49 ± 0.01 | 5.97 ± 0.04 | 1.83 ± 0.02 | 0.95 ± 0.01 | 1.08 ± 0.03 | 0.281 |

For each run, pool valid pixels across frames. The boundary mask includes both endpoints of each valid, finite four-neighbor GT pair with an absolute disparity jump greater than 3 px. Take the union without dilation and include valid negative disparities. Divide the total absolute boundary error by the total boundary pixel count. Frames with empty masks contribute zero to both sums.

## Paired scene comparison

The [scene and seed CSV](scene_seed_scores.csv) contains 420 scores from Tables R4.1a–b. The [decimal arithmetic check](SCENES.md) reconstructs the 84 scene means and 42 signed differences below.

The [reported differences](07_scene_deltas.csv) define the unit of resampling. The bootstrap uses NumPy `default_rng(2026)` to draw one 10,000 × 21 matrix of scene indices with replacement. Both metrics use the same draws. The 2.5th and 97.5th percentiles describe variation across scenes conditional on their five-run summaries. These means give one vote to each scene. Table 6 weights pixels across the retained frames in each run.

| Metric | Mean difference (px) | 95% scene interval (px) | Scenes with lower error |
| --- | ---: | ---: | ---: |
| EPE | −0.0700 | [−0.0926, −0.0481] | 19 / 21 |
| B-EPE | −0.2000 | [−0.2601, −0.1401] | 20 / 21 |

Both errors are lower in 18 scenes. To apply the same procedure to another paired CSV, run `python -m scripts.verify_r7 --deltas out/five_runs/scene_deltas.csv`.

<details>
<summary>Table 7, p. 22 · All 21 paired differences in pixels</summary>

| Scene | ΔEPE (px) | ΔB-EPE (px) |
| --- | ---: | ---: |
| S01 | -0.0421 | -0.0761 |
| S02 | -0.0673 | -0.3496 |
| S03 | -0.0412 | -0.2570 |
| S04 | -0.0557 | -0.0576 |
| S05 | -0.1276 | -0.3836 |
| S06 | -0.0421 | -0.3196 |
| S07 | -0.1722 | -0.3130 |
| S08 | +0.0215 | -0.0734 |
| S09 | -0.0262 | -0.3234 |
| S10 | -0.1001 | -0.1947 |
| S11 | +0.0305 | -0.1782 |
| S12 | -0.0787 | -0.1878 |
| S13 | -0.0344 | -0.1268 |
| S14 | -0.1475 | -0.4229 |
| S15 | -0.0725 | -0.1068 |
| S16 | -0.0537 | -0.1181 |
| S17 | -0.1030 | -0.0855 |
| S18 | -0.1125 | -0.4509 |
| S19 | -0.0243 | -0.0676 |
| S20 | -0.0770 | +0.1129 |
| S21 | -0.1439 | -0.2203 |

</details>

## Controls

In panel b, `H−E` sets each gate to one with E's weights. Its EPE and B-EPE changes are +0.09 and +0.26 px for ViT-S, and +0.14 and +0.39 px for ViT-L. The interaction is `(E−D)−(C−B)`. Panel c holds the RGB modality fixed for `E−G` and `C−F`. With GAM, `E−G` gives 0.00 and −0.02 px for ViT-S, and −0.01 and −0.02 px for ViT-L. The interaction is `(E−G)−(C−F)`. Each contrast uses values from its own panel and prior.

See [evaluation commands](../../REPRODUCIBILITY.md#training-and-evaluation) for generating new measurements and [implementation profiles](../reference_impl/README.md) for the separate module count of the repository model.
