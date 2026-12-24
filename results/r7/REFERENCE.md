# Reprojecting measured SPECK3D reference scans

R7 Section 4.1 and the response to Reviewer 4, Comment 2 (response pp. 23–26) describe the two marker registrations, the 36 perturbations and the scoring domains. The [point projection script](../../scripts/reproject_reference.py) accepts measured surface samples and exports left-grid reference maps for the [analysis script](../../scripts/reference_analysis.py).

[Table 1](01_reference.csv) measures **agreement under the shared calibration**. Calibration biases can affect both reconstructions in the same direction. The residuals quantify disagreement and sensitivity. Absolute accuracy would require an external reference with independently characterized uncertainty.

## Input for each frame

Keep the original stereo images, rectification and detected camera markers fixed. Use one JSON line per frame. File paths are relative to the manifest.

```json
{"scene_id":"example_A","scan":"scan_A.npz","rescan":"rescan_A.npz","predictions":{"tca":"tca.npy","selective":"selective.npy"},"sgm":{"disparity":"sgm.npy","mask":"sgm_valid.png","convention":"left-right"}}
```

Only `scan` is required. `rescan` supplies an independently measured surface of the unchanged scene. Both NPZ files use numeric arrays with one 3D vector per row.

| Array | Original scan | Independent scan | Coordinates |
| --- | --- | --- | --- |
| `points_mm` | N × 3 | N′ × 3 | Dense samples of each measured surface, in that scan's own coordinate frame |
| `scanner_markers_mm` | M × 3 | M × 3 | Marker positions measured in each scan, in the same physical marker order |
| `camera_markers_mm` | M × 3 | Reused from original | Matched markers in the rectified left camera frame, in mm |
| `normals` | N × 3 for `--perturb` | Unused | Consistently oriented scanner-frame surface normals, normalized by the exporter |

Use at least three non-collinear markers. The exporter estimates the proper rigid transform `P = R Q + t` by SVD, where Q denotes camera markers and P denotes scanner markers. Each scan gets its own fit. Surface samples transform back to the rectified left frame as `Rᵀ (X − t)`. The registration uses only the matched markers. The third-camera transform belongs to the prior alignment path.

## Export and score

Use the TCAStereo Python environment from the repository root. The example uses the [capture calibration](../../configs/capture/README.md) at half resolution. Select the calibration matching each capture set.

```powershell
python -m scripts.reproject_reference --manifest data/scans.jsonl --calibration configs/capture/calibration.json --size 640 512 --perturb --output out/projected
python -m scripts.reference_analysis --grid
python -m scripts.reference_analysis --manifest out/projected/references.jsonl --include-zero --output out/reference
```

- `settings.json` records the scaled geometry, ordered perturbations and hashes of the manifest and calibration. `registration.jsonl` records each scan hash, fitted transform and marker residuals in mm. `references.jsonl` links the maps to the predictions.
- For a standard positive baseline, `D = x_right − x_left = cx_right − cx_left − fx B / Z`. Scaling to the target grid scales focal lengths and principal points. The baseline stays fixed. The exporter stores signed subpixel disparities as float32 arrays. NaN marks invalid pixels. Use `--include-zero` to preserve true zero disparities. Supply an explicit SGM mask if its encoding uses zero to mark invalid pixels.
- The exporter rounds projected coordinates to the nearest pixel center in each rectified grid for visibility. Each camera retains its own nearest positive depth. A point must be visible in both. The disparity uses continuous coordinates before rounding. Dense sampling matters because this point rasterizer leaves unsampled pixels invalid.
- For each perturbation, the exporter shifts the surface along the normal by ±0.02 mm, translates the result by ±0.36 mm along one rectified camera axis, then shifts the right principal point by −0.28, 0 or +0.28 pixels on the output grid. All 36 maps are projected independently. Omit `--perturb` to export only the original and optional independent reconstruction.
- Optional predictions use left-minus-right pixel disparities. A bare `sgm` path uses right-minus-left pixels. An object can specify `convention`, `mask` and `scale`. For previously screened pairs, `subset` accepts `retained` or `rejected`. When supplied, SGM determines the screening decision.

## Reading the statistics

| Comparison | Inputs and denominators | Output |
| --- | --- | --- |
| Table 1, joint perturbations | Pool individual differences on the common valid pixels of each perturbed map and its original. Boundaries come from the original. | `agreement.csv` |
| Table 1, independent reconstruction | Pool differences on common valid pixels of the 200 retained reference pairs. | `agreement.csv` |
| [Table 2](02_sensitivity.csv), sensitivity | Intersect all 37 masks. Group by per-pixel RMS over 36 residuals. EPE uses all pixels in a band. B-EPE uses the projected boundary inside it. | `joint_coverage.csv`, `domains.csv`, `scores.csv` |
| Table 2, reference replacement | Keep both predictions fixed for each of the 200 frames. Use common support and the same projected boundary for both targets. | `replacement_projected` and `replacement_independent` in `scores.csv` |
| [Table 3](03_screening.csv), screening | Apply the SGM Bad3 rule to all 3,518 candidates. Score the 3,230 retained pairs against the original projection and the 288 rejected pairs against independent scans. | `screening.csv`, `retained_projected` and `rejected_independent` in `scores.csv` |

A band covers its fraction of **jointly valid pixels**. B-EPE weighting uses the separate boundary fractions. For [Table 3](03_screening.csv), compute each group's error by pooling its pixels first. Combine these two scores by pair count, `(3230 e_retained + 288 e_rejected) / 3518`. This statistic uses two reference sources.

The displayed Table 2 band percentages yield EPE estimates of 0.560 px for Selective-IGEV and 0.491 px for TCAStereo. On the 200-frame reference replacement subset, the EPE gap remains −0.07 px and the B-EPE gap moves from −0.21 to −0.20 px. The [verifier](../../scripts/verify_r7.py) checks both calculations using the printed precision.

For a pixel tracking the same surface sample across the three right-camera shifts, the shifts cancel the linear terms in the mean squared residual. Its squared RMS equals the mean squared residual over the 12 zero-shift geometries plus `(2/3) × 0.28²` px². The [geometry tests](../../tests/test_reference_reprojection.py) exercise this identity on synthetic samples, check independent SVD fits, visibility and scaling, and pass the exported maps through the scoring script.

```powershell
python -m unittest discover -s tests -p test_reference_reprojection.py -v
```
