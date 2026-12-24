# TCAStereo

*Depth Estimation with Monocular Prior for Tri-Camera Active Stereo Matching*

[Paper tables and scene statistics](results/r7/README.md) · [Reproduction guide](REPRODUCIBILITY.md) · [三目推理](INFERENCE.md) · [双目对比测试](baselines/README.md)

## Reproduction resources

The submitted R7 response cites [revision 9ef0bcd](https://github.com/ChenhuiShen/TCAStereo/tree/9ef0bcdd3292f945a025d28bd36021a078b0ca52). The current branch adds [fusion controls for new experiments](REPRODUCIBILITY.md#fusion-controls) and [measurements of the public implementation](results/reference_impl/README.md). The paper tables retain the submitted values.

**[SPECK3D dataset.rar on Baidu Netdisk](https://pan.baidu.com/s/1w0DNfxQ6qwRQoeb6KXa3zg?pwd=he2j)** · Extraction code **`he2j`**

| Resource | Entry points |
| --- | --- |
| Code and environments | [Reproduction guide](REPRODUCIBILITY.md) · [Training](train_tca.py) · [Inference](infer_tca.py) · [Setup](scripts/setup_tca.py) |
| Pretrained weights | [Stereo downloads and checksums](baselines/weights.py) · [Depth Anything V2](scripts/setup_tca.py) · [Synthetic fusion demo](weights/tca_synthetic_demo.pth) |
| R7 results | [Tables 1–12 and Figure 12](results/r7/README.md) · [Experiment settings](results/r7/protocol.json) · [Bootstrap and control contrasts](results/r7/summary.json) |
| Parameter accounting | [Table 4 counting conventions](results/r7/parameter_scope.csv) · [Active ViT-S/B/L parameters](results/reference_impl/README.md#active-vit-parameters) · [ViT-S profiles and feature shapes](results/reference_impl/README.md) |
| SPECK3D scene scores | [420 scores by scene and seed](results/r7/scene_seed_scores.csv) · [Recompute Table 7](results/r7/SCENES.md) |
| Reference geometry | [Register and reproject scans](results/r7/REFERENCE.md) · [Measure sensitivity and reference agreement](scripts/reference_analysis.py) |
| Capture geometry | [Camera parameters, external RT and native reference statistics](configs/capture/README.md) · [Conversion](scripts/convert_capture.py) |
| Data and calibration | [Index format](configs/speck3d.index.example.jsonl) · [Intrinsics template](configs/calibration.example.json) · [External RT template](configs/rt_left_to_texture.example.json) |
| Scene partition | [Split and validate manifests](scripts/split_speck3d.py) · [Scene and pair counts](REPRODUCIBILITY.md#scene-split) |
| Signed stereo | [Benchmark presets](baselines/benchmark.py) · [Baseline runner](baselines/run.py) · [Signed cost volumes](baselines/signed.py) · [Adapters](baselines/models.py) |
| Evaluation | [KITTI-2012 and KITTI-2015](results/r7/KITTI.md) · [Shared scoring and repeated runs](scripts/evaluate.py) · [Metric definitions](baselines/data.py) · [Regression tests](tests/test_reproduction.py) |

## Dataset splits

[Download the R7 workbook](results/r7/TCAStereo_R7.xlsx) · [Split counts as CSV](results/r7/dataset_splits.csv) · [KITTI results](results/r7/README.md#kitti-local-validation) · [SPECK3D results](results/r7/README.md#speck3d-held-out-test)

R7 Section 4.1, pp. 14 and 17. Counts are stereo pairs. The last column identifies the split scored in the paper.

| Dataset | Width × height (px) | Training | Validation | Test | Scored split |
| --- | ---: | ---: | ---: | ---: | --- |
| SceneFlow | 960 × 540 | 35,454 | — | 4,379 | [Test, Table 4](results/r7/04_sceneflow.csv) |
| KITTI-2012 | 1240 × 376 | 155 | 39 | 195 | [Local validation, Table 5](results/r7/05_kitti.csv) |
| KITTI-2015 | 1242 × 374 | 160 | 40 | 200 | [Local validation, Table 5](results/r7/05_kitti.csv) |
| SPECK3D | 640 × 512 | 22,818 | — | 3,230 | [Held-out test, Table 6](results/r7/06_speck3d.csv) |

**KITTI.** Seed 42 partitions the 194 and 200 labeled training pairs into training and local validation. The test column lists the official test sets. Table 5 scores the 39 and 40 local validation pairs.

**SPECK3D.** The 26,048 retained pairs come from 175 training scenes and 21 held-out test scenes. [Table 3](results/r7/03_screening.csv) accounts for all 3,518 test candidates, of which 3,230 were retained and 288 rejected. The 21 test scenes serve only for final evaluation.

## R7 results

Run the following from the repository root with NumPy installed to check the 420 scene scores, [21 paired scene differences](results/r7/07_scene_deltas.csv), 10,000-draw intervals, screening totals and camera controls.

```powershell
python -m scripts.verify_r7
```

| R7 SPECK3D | EPE (px) | B-EPE (px) |
| --- | ---: | ---: |
| Selective-IGEV, Table 6 | 0.56 ± 0.00 | 1.28 ± 0.03 |
| TCAStereo, Table 6 | 0.49 ± 0.01 | 1.08 ± 0.03 |
| Equal-weight paired difference, Table 7 | −0.0700 | −0.2000 |
| 95% paired scene interval | [−0.0926, −0.0481] | [−0.2601, −0.1401] |

## Architecture

Select `--architecture r7` for the three-level ConvGRU reference implementation. The synthetic demonstration uses `--architecture legacy` for its LSTM checkpoint.

* The third RGB/texture camera is geometrically related to the left infrared camera through an external rigid transformation (RT).
* GEM enhances geometric structures at four scales—1/4, 1/8, 1/16, and 1/32—using a Gaussian residual, FFT and four learnable frequency-domain kernels. Use `--gem-weights real` for real maps or `--gem-weights complex` for the original public checkpoint format.
* R7 GAM projects stereo depth into the texture camera, fits the reciprocal inverse-depth cue to axial depth with RANSAC and returns disparity and support on the left grid. The `--prior-view left` branch aligns the native left image directly.
* R7 FIU uses a shared encoder on the aligned and recurrent disparities. Its sigmoid gate attenuates each signed stereo update on the projected support.
* Depth Anything V2 uses the official implementation with frozen weights and supports either online inference or offline monocular-depth caching.

## Project Structure

```text
core/TCAStereo.py                 Main tri-camera network
core/tca/gem.py                   Geometric Enhancement Module
core/tca/gam.py                   Global Alignment Module, RANSAC, and projection
core/tca/fiu.py                   Fusion Iteration Unit
core/tca/calibration.py           Intrinsics, external RT, units, and direction handling
core/tca/depth_anything.py        Frozen Depth Anything V2 adapter
core/tri_camera_dataset.py        JSONL-based tri-camera training dataset
infer_tca.py                      Tri-camera inference
train_tca.py                      Tri-camera training
configs/                          Calibration, RT, and manifest examples
third_party/Depth-Anything-V2/    Official Depth Anything V2 source code
tests/test_tca_modules.py         Geometry, gradient, and interface unit tests
scripts/setup_baselines.py       Isolated environment and synthetic disparity checks
baselines/run.py                 Stereo baseline inference and evaluation
```

## 1. Installation

For tri-camera inference, see [环境准备、演示权重与三目推理](INFERENCE.md). The following command sets up an isolated environment and runs the synthetic demo on CPU.

```powershell
python scripts/setup_tca.py --backend cpu --encoder vits --demo
```

The included weights cover GEM and FIU after eight synthetic optimization steps. The script downloads the stereo base and builds a full demo checkpoint locally. Use a calibrated, trained checkpoint for actual measurements.

It is recommended to create a CUDA-enabled PyTorch environment before installing the dependencies:

```powershell
pip install -r requirements.txt
```

The official Depth Anything V2 source is included. Install the frozen ViT-L weights with `python scripts/setup_tca.py --backend cu128 --encoder vitl` for the CUDA example.

The ViT-S weights are licensed under Apache-2.0, whereas the ViT-B and ViT-L weights are licensed under CC-BY-NC-4.0. Before industrial or commercial deployment, verify the applicable terms in the official licenses.

## 2. Calibration and External RT

The following transformation convention is used internally:

```text
X_texture = T_left_to_texture * X_left
```

See the [calibrated example and frame counts](configs/capture/README.md). For another rig, adapt these templates.

* `configs/calibration.example.json`: intrinsics of the left and texture cameras, stereo baseline, and calibration image resolution;
* `configs/rt_left_to_texture.example.json`: external RT for the third camera.

If your transformation matrix maps the texture camera to the left camera, specify the following in the RT file:

```json
{"direction": "texture_to_left"}
```

The loader will automatically invert the transformation. The RT loader supports JSON, YAML, NPY, NPZ, and 3×4 or 4×4 TXT files. JSON and YAML files may specify `translation_unit` as `m`, `cm`, or `mm`. All values are converted to meters internally.

For the standard positive baseline use `disparity_sign=1` with `disparity_offset=cx_left-cx_right`. The network stores `x_left-x_right`. Convert R7 projected labels at the data loader with `--gt-convention right-left`. See [coordinate conventions](REPRODUCIBILITY.md#calibration-and-coordinates).

## 3. Inference

```powershell
python infer_tca.py `
  --architecture r7 --shining --max-disp 512 `
  --left "data/test/left/*.png" `
  --right "data/test/right/*.png" `
  --texture "data/test/rgb/*.png" `
  --calibration configs/calibration.json `
  --rt configs/rt_left_to_texture.json `
  --checkpoint checkpoints/tca/tca_step_0080000.pth `
  --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth `
  --mixed-precision `
  --output-directory out/tca
```

By default, inference performs 32 FIU iterations, consistent with the setting used in the paper. The following files are generated for each sample:

* `*_disparity.npy/.pfm/.png`: final disparity;
* `*_depth_m.npy` and `*_valid.png` contain final left-camera depth in metres and its valid mask.
* `*_aligned_depth.npy/.png`: monocular depth aligned by GAM and transformed into the left-camera coordinate system;
* `*_alignment.json`: `alpha`, `beta`, projection coverage, and runtime statistics.

For an [offline prior](REPRODUCIBILITY.md#offline-priors), use `--mono-depth "cache/*.npy"`. In this case, the Depth Anything V2 weights do not need to be loaded.

## 4. Training

From the TCAStereo environment, download the verified Scene Flow initialization with `python -m baselines.weights --methods mocha`. The [initializer](scripts/initialize_stereo.py) transfers shared stereo tensors. This is a starting point for new training runs. For your own compatible pretrained stereo model, replace `--init-mocha` and its argument with `--restore-checkpoint path/to/stereo.pth`.

For projected labels with a validity mask covering valid zeros, add `--include-zero` to the training and scoring commands. The training manifest uses the JSONL format, with one synchronized sample per line. See `configs/train_manifest.example.jsonl`:

```json
{"left":"left.png","right":"right.png","texture":"rgb.png","disparity":"disp.pfm","calibration":"calibration.json","rt":"rt.json"}
```

The `calibration` and `rt` files can be specified individually for each sample or globally through command-line arguments. Because the texture camera does not share the same pixel coordinate system as the left camera, training crops are applied only to the left and right infrared images and the ground-truth disparity. The principal point of the left camera is updated accordingly. The complete field of view of the texture image is retained, and GAM performs fusion through explicit geometric projection.

```powershell
python train_tca.py `
  --architecture r7 --loss-protocol r7 --shining --max-disp 512 `
  --gt-convention right-left --seed 0 `
  --manifest datasets/speck3d/train.jsonl `
  --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth `
  --init-mocha checkpoints/baselines/mocha-stereo.pth `
  --image-size 256 512 `
  --batch-size 4 `
  --train-iters 22 `
  --num-steps 80000 --lr 0.0001 `
  --mixed-precision
```

The training script uses AdamW with `beta=(0.9, 0.999)` and a weight decay of `1e-4`, together with polynomial learning-rate decay, final smooth-L1 supervision, and iterative L1 supervision. Depth Anything V2 remains frozen throughout training.

Both initialization paths require all retained frozen feature layers. GEM and FIU require training or fine-tuning with tri-camera data. Inference checks every enabled stereo and fusion module. The frozen depth prior is supplied separately.

## 5. Testing

### TCAStereo

```powershell
python -m unittest discover -s tests -v
```

The unit tests cover RT direction and unit handling, RANSAC-based global alignment, GEM gradient propagation, FIU valid-region handling, and the Depth Anything V2 tensor interface.

### Stereo baselines

Compare **11 stereo methods** on the same rectified pairs. The seven neural models are RAFT-Stereo, IGEV-Stereo, MoCha-Stereo, Selective-IGEV, IGEV++, DLNR and MC-Stereo. BM, SGBM, Census and ZNCC run without weights.

From the repository root, use Git and Python 3.9–3.12. The [installer](scripts/setup_baselines.py) pins the submodules, checks the Scene Flow checkpoints and runs a [signed shift test](baselines/signed_check_cpu.csv). The second command runs the two example pairs on CPU.

```powershell
python scripts/setup_baselines.py --backend cpu
.\.venv-baselines\Scripts\python.exe -m baselines.run --manifest configs/baselines.example.jsonl --methods bm sgbm census zncc raft igev mocha selective igevpp dlnr mcstereo --max-width 224 --num-disp 64 --iters 6
```

On Linux use `./.venv-baselines/bin/python`. Install only the classical methods with `python scripts/setup_baselines.py --backend opencv` or select a subset with `--methods`. See the [deployment guide (中文)](baselines/README.md) and [benchmark runner](baselines/benchmark.py) for Scene Flow, KITTI-2012, KITTI-2015 and SPECK3D inference and scoring.

## 6. Practical Data Acquisition Considerations

* The three cameras must be hardware-synchronized, or their temporal offset must be negligible. GAM cannot compensate for temporal misalignment in dynamic scenes.
* The RT should be obtained through joint calibration between the left infrared camera and the texture camera. The intrinsics must correspond to the currently rectified left camera.
* The stereo `baseline`, RT translation, and ground-truth depth must use consistent units. The example configuration accepts translations in millimeters, which are converted to meters at runtime.
* GAM relies on the initial stereo depth to establish correspondences for RANSAC. When severe reflections, extensive occlusions, or large calibration errors are present, inspect the projection coverage and `alpha/beta` values recorded in the output JSON file.
* The [R7 evaluation guide](REPRODUCIBILITY.md#training-and-evaluation) describes how to associate predictions with the training seed, configuration, checkpoint and common scoring masks.
