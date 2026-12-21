# R7 numerical results

*Depth Estimation with Monocular Prior for Tri-Camera Active Stereo Matching*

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
| Table 4, p. 18 | [SceneFlow](04_sceneflow.csv) | Error, time per pair and parameter count |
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

## Paired scene comparison

The [reported differences](07_scene_deltas.csv) define the unit of resampling. The bootstrap uses NumPy `default_rng(2026)` to draw one 10,000 × 21 matrix of scene indices with replacement. Both metrics use the same draws. The 2.5th and 97.5th percentiles describe variation across scenes conditional on their five-run summaries. These means give one vote to each scene. Table 6 weights pixels across the retained frames in each run.

| Metric | Mean difference (px) | 95% scene interval (px) | Scenes with lower error |
| --- | ---: | ---: | ---: |
| EPE | −0.0700 | [−0.0926, −0.0481] | 19 / 21 |
| B-EPE | −0.2000 | [−0.2601, −0.1401] | 20 / 21 |

Both errors are lower in 18 scenes. To apply the same procedure to another paired CSV, run `python -m scripts.verify_r7 --deltas out/five_runs/scene_deltas.csv`.

## Controls

In panel b, `H−E` sets each gate to one with E's weights. Its EPE and B-EPE changes are +0.09 and +0.26 px for ViT-S, and +0.14 and +0.39 px for ViT-L. The interaction is `(E−D)−(C−B)`. Panel c holds the RGB modality fixed for `E−G` and `C−F`. With GAM, `E−G` gives 0.00 and −0.02 px for ViT-S, and −0.01 and −0.02 px for ViT-L. The interaction is `(E−G)−(C−F)`. Each contrast uses values from its own panel and prior.

See [evaluation commands](../../REPRODUCIBILITY.md#training-and-evaluation) for generating new measurements and [implementation parameters](../reference_impl/vits_parameters.csv) for the separate module count of the repository model.
