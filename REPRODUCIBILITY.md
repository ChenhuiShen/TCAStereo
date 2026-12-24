# SPECK3D reproduction guide

The [R7 numerical results](results/r7/README.md) cover Tables 1–12 and Figure 12 of *Depth Estimation with Monocular Prior for Tri-Camera Active Stereo Matching*. Use `python -m scripts.verify_r7` for the table checks. The commands below run from the repository root. The synthetic example works independently of the dataset.

## Start with a runnable example

Use 64-bit Python 3.9–3.12 and Git. The commands below use PowerShell. On Linux replace `.\.venv-tca\Scripts\python.exe` with `./.venv-tca/bin/python` and do the same for `.venv-baselines`. Each scoring or baseline run needs a fresh output directory.

```powershell
git clone -b main https://github.com/ChenhuiShen/TCAStereo.git
cd TCAStereo
python scripts/setup_tca.py --backend cpu --encoder vits --demo
python scripts/setup_baselines.py --backend cpu
.\.venv-tca\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-baselines\Scripts\python.exe -m baselines.run --manifest out/tca_demo/demo.jsonl --methods bm sgbm raft igev mocha --bidirectional --max-disp 32 --iters 4 --output out/demo_signed
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --manifest out/tca_demo/demo.jsonl --predictions tca=out/tca_demo/results bm=out/demo_signed/bm sgbm=out/demo_signed/sgbm raft=out/demo_signed/raft igev=out/demo_signed/igev mocha=out/demo_signed/mocha --allow-demo --output out/demo_scores
```

Inspect `out/demo_scores/summary.csv`, `scenes.csv` and `frames.csv`. All six methods should score the same 8,192 ground-truth pixels for the single synthetic sample. This checks file formats and metrics. The demo uses a synthetic prior, a positive-only TCAStereo initialization and method-specific search settings for a pipeline check. The diagnostic printed by `scripts.demo_tca` excludes the first 20 columns. The shared evaluator scores the whole valid image.

## Code and pretrained weights

| Component | Implementation and weight source | How to obtain it |
| --- | --- | --- |
| TCAStereo | [Network](core/TCAStereo.py), [backbone](core/Speckle_Stereo.py), [GEM](core/tca/gem.py), [GAM](core/tca/gam.py), [FIU](core/tca/fiu.py) | Use [train_tca.py](train_tca.py) with a compatible local checkpoint or the [MoCha-Stereo initializer](scripts/initialize_stereo.py). The example below saves the final checkpoint at step 80,000. |
| Demonstration | [GEM and FIU weights](weights/tca_synthetic_demo.pth), [conversion](core/tca/demo_weights.py), [synthetic training](scripts/demo_tca.py) | `--demo` assembles `checkpoints/tca/tca_synthetic_demo_full.pth` from MoCha-Stereo and eight synthetic training steps. See [exact demo settings](INFERENCE.md). |
| Frozen RGB prior | [Adapter](core/tca/depth_anything.py), [official source](third_party/Depth-Anything-V2), [ViT-L weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) | `python scripts/setup_tca.py --backend cu128 --encoder vitl` installs `checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth`. ViT-S is used for the CPU example. |
| RAFT-Stereo | [Pinned code](third_party/RAFT-Stereo), [Scene Flow](https://drive.google.com/file/d/1WqCGS2DikrBE8Ax0Z52pTtyCLvkt8lR5/view) | `checkpoints/baselines/raftstereo-sceneflow.pth` |
| IGEV-Stereo | [Pinned code](third_party/IGEV), [Scene Flow](https://drive.google.com/file/d/16e9NR_RfzFdYT5mPaGwpjccplCi82C2e/view) | `checkpoints/baselines/sceneflow.pth` |
| MoCha-Stereo | [Pinned code](third_party/MoCha-Stereo), [Scene Flow](https://github.com/ZYangChen/MoCha-Stereo/releases/tag/MoCha-Stereo-V1) | `checkpoints/baselines/mocha-stereo.pth` |
| Selective-IGEV | [Pinned code](third_party/Selective-Stereo), [Scene Flow](https://drive.google.com/file/d/1N0VfCFcAwSEPeXdWcrSS0JlNa4xm2gIn/view) | `checkpoints/baselines/selective-igev.pth` |
| IGEV++ | [Pinned code](third_party/IGEV-plusplus), [Scene Flow](https://drive.google.com/file/d/1n8tu7eoByY_Xpyox5XJnjJC_bGBM2r4M/view) | `checkpoints/baselines/igev-plusplus.pth` |
| DLNR | [Pinned code](third_party/DLNR), [Scene Flow](https://github.com/David-Zhao-1997/High-frequency-Stereo-Matching-Network/releases/download/v1.0.0/DLNR_SceneFlow.pth) | `checkpoints/baselines/dlnr.pth` |
| MC-Stereo | [Pinned code](third_party/MC-Stereo), [Scene Flow](https://drive.google.com/file/d/1jfPeAOvjmyMNNftl1cANQICtvLaYprli/view) | `checkpoints/baselines/mc-stereo.pth` |
| Census and ZNCC | [Window matching](baselines/classical.py) | `python scripts/setup_baselines.py --backend opencv` requires no weights |
| BM and SGBM | [OpenCV configuration](baselines/models.py) | `python scripts/setup_baselines.py --backend opencv` requires no weights |

Both installers accept `cpu`, `cu126` and `cu128`. The deep baseline installer initializes seven [submodules](.gitmodules) by default. Select a subset with `--methods selective igevpp dlnr mcstereo` and pass the same selection to the offline weight check. Record `git rev-parse HEAD` and `git submodule status` with results. [Pinned baseline hashes](baselines/weights.py) and [prior hashes](scripts/setup_tca.py) are checked during download. Run `python -m baselines.weights --check-only` for offline verification. The synthetic fusion checkpoint has SHA-256 `7716a046ac3dd97aa7bf79200db8c3e96e085cf1a69946e3da95eb0562661f1e`. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Dataset files

**[Download dataset.rar from Baidu Netdisk](https://pan.baidu.com/s/1w0DNfxQ6qwRQoeb6KXa3zg?pwd=he2j)** · Extraction code **`he2j`**. After local extraction, map the paths to the fields below.

Section 4.1 describes synchronized IR stereo and RGB captures under nine speckle patterns. The reference geometry was obtained by laser scanning and marker registration, projected into the image plane and checked for consistency with SGM. Scanner registration and the inter-camera RT used at inference have different coordinate frames.

Prepare a UTF-8 `data/index.jsonl` with one synchronized sample per line. Start from [two illustrative rows](configs/speck3d.index.example.jsonl). Replace every example path and identifier with an actual local record. Paths in each index or manifest are relative to that file. Absolute paths also work. Global CLI paths such as `--calibration` and `--rt` resolve from the working directory.

| Field | Contract |
| --- | --- |
| `scene_id`, `split` | Stable physical scene ID as a string and its `train` or `test` label (`val` is accepted for test). All repeated views, patterns and frames of one scene share its ID. Optional `pattern_id` is preserved. |
| `left`, `right` | Rectified 8-bit grayscale or RGB stereo views, same size. The paper reports 640 × 512 pixels (width × height). |
| `texture` | Synchronized third-camera image. Preserve its own field of view and corresponding intrinsics. |
| `disparity` | Single-channel left-grid GT in pixels. Use float32 NPY or PFM to preserve negative values. Convert scaled or offset encodings to signed pixel units before training. |
| `mask` | Optional single-channel validity mask, same size as GT. Finite values greater than zero mark valid measurements. |
| `calibration`, `rt` | Per-rig or per-frame files, shared paths allowed. `rt_direction` is an optional explicit direction override. |
| `mono_depth` | Optional cached relative prior on the texture grid. Omit it for online inference and end-to-end timing. Choose one prior source for the whole training run. |
| `mono_view` | Optional `texture` or `left` declaration for the cached prior. See [offline priors](#offline-priors). |

### Offline priors

Run [cache_depth_prior.py](cache_depth_prior.py) once per view and scene. This example uses the frozen public ViT-S encoder. Add `--prior-blocks 0 1 2 3` to generate a four-block cache for a model trained with those outputs.

```powershell
python cache_depth_prior.py --images "data/S01/rgb/*.png" --prior-view texture --encoder vits --checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --device cpu --output-directory cache/S01/rgb
```

For `001.png`, reference `001_depth_anything_v2.npy` in `mono_depth`. Keep the adjacent `.npy.json` with it. The metadata records camera view, encoder, block indices, input size and SHA-256 hashes of the checkpoint, source image and cache. The reader checks the source hash when an image is provided. The writer refuses duplicate stems or existing output names. Use a fresh folder if you change settings.

For native left-view alignment, generate the cache from the left image with `--prior-view left`. The map must match the full unpadded left grid. A legacy file without a sidecar can use `"mono_view":"left"` in the manifest. This declaration is required when the same record also names a third-camera image. An untagged legacy map has no automatic encoder or source check. The direct tensor API expects RGB in the range 0–255. When calling the depth adapter with values already in 0–1, use `pixel_scale=1`.

## Scene split

See the [dataset split table](README.md#dataset-splits), [CSV](results/r7/dataset_splits.csv) and [Excel workbook](results/r7/TCAStereo_R7.xlsx) for the R7 partitions. The counts below refer to SPECK3D.

| Section 4.1 | Physical scenes | Stereo pairs |
| --- | ---: | ---: |
| Training | 175 | 22,818 |
| Held-out test | 21 | 3,230 |
| Total retained | 196 | 26,048 |

Keep all views of the same scene together. When a manifest includes `split`, training accepts only `train` rows. Reserve the 21 test scenes for final evaluation. The filename `val.jsonl` is the loader alias for this held-out split. [The splitter](scripts/split_speck3d.py) validates labels, scene separation, repeated stereo and GT file paths, existence of referenced files, calibration and RT. It rebases paths and writes `train.jsonl`, `val.jsonl` and `scenes.json` with per-scene counts, assignment source and input hash. The optional count check compares both scene and frame totals. `scenes.json` also records per-pattern pair totals and scene membership when `pattern_id` is supplied. The [screening table](results/r7/03_screening.csv) accounts for the 3,518 test candidates separately.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.split_speck3d --index data/index.jsonl --output data/splits --paper-counts
```

For a **new experiment** with no split labels, omit `split` on all rows. The splitter orders distinct IDs by SHA-256 of the UTF-8 string `17:<scene_id>` and assigns the first 21 to the held-out split. Seed 17 is a repository example. The actual frame totals can differ. The script refuses to replace existing labels. Report this split separately and preserve the generated `scenes.json`.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.split_speck3d --index data/unlabelled.jsonl --val-scenes 21 --seed 17 --output data/new_split
```

## Calibration and coordinates

See the [two calibrated capture examples](configs/capture/README.md) for measured matrices, a separate RT and reference counts. [Intrinsics](configs/calibration.example.json) and [RT](configs/rt_left_to_texture.example.json) illustrate the schema. Use measured values for the actual rectified rig. The [loader](core/tca/calibration.py) validates focal lengths and the rigid rotation, converts lengths to metres, inverts reverse RT, rescales intrinsics and adjusts the principal point for padding. Rectification and distortion correction must precede inference.

- `K_left` and `K_texture` are 3 × 3 pinhole intrinsics in pixels. Supply `left_image_size` and `texture_image_size` as [width, height]. The stereo `baseline` is the positive IR camera spacing. It is independent of the norm of the translation to the RGB camera.
- `X_texture = R X_left + t` uses column vectors. Store `R` and `t` or a 3 × 4 / 4 × 4 matrix. Declare `translation_unit` and `length_unit` in `mm`, `cm` or `m`. Set `direction` to `texture_to_left` if the stored transform is reversed.
- `d = x_left - x_right` in the code. The horizontal offset in the paper's Eq. (2), which samples the right feature at `w + offset`, equals `-d`. For R7 projected references `x_right - x_left`, use `--gt-convention right-left` in training, baseline scoring and evaluation. This negates GT once at the file boundary. The default `left-right` reads labels already in network coordinates. P0, aligned disparity, recurrent updates, supervision and saved predictions all use the network convention.
- `Z_left = fx * baseline_m / (disparity_sign * (d - disparity_offset))`. The offset is the infinity-plane disparity at the reference resolution. Only positive effective denominators above 0.001 px yield depth. Scoring uses the reference mask independently of metric depth conversion.
- [Synthetic calibration](scripts/demo_tca.py) uses focal length 120 px, principal point (63.5, 31.5), a 50 mm stereo baseline, identity rotation and translation (−25, 0, 0) mm. This fixture tests a translated third camera. These numbers apply only to the generated 128 × 64 example.

## Signed disparity

In this code, bidirectional means a signed displacement at each **left** pixel. `--bidirectional --max-disp D` enables the adapters. The baseline CLI requires a positive multiple of 32 for D. Use the same full-resolution D across methods and record it. R7 uses D = 512 on SPECK3D, and the 0 to 192 px range on SceneFlow and KITTI. The half-resolution Middlebury and native-resolution ETH3D settings use bounds of 512 and 128 px.

| Method | Adaptation |
| --- | --- |
| TCAStereo | `--shining` selects [signed group correlation and regression](core/submodule.py). [Geometry](core/geometry.py) offsets the disparity lookup by the zero plane. |
| IGEV-Stereo, Selective-IGEV and MoCha-Stereo | [Signed cost adapter](baselines/signed.py) replaces the volume, initial expectation and recurrent sampler within each forward pass. At quarter resolution set `M = D / 4`. The 2M planes represent `d_low = -M, ..., M-1`. Plane `i` correlates left column `x` with right column `x - (i - M)`. Unmatched columns receive zeros. The initial estimate is the probability-weighted mean of these signed coordinates. Sampling uses `d_low + M` in the volume and `x - d_low` for all-pairs correlation. |
| IGEV++ | [Three-range adapter](baselines/igev_plus.py) centers the short, medium and long volumes at disparity zero. Their bounds in pixels are min(D, 192), min(D, 384) and D. Small volumes are padded during 3D aggregation and cropped before softmax. Sampling corrects the origin separately for each resolution. |
| MC-Stereo | [Multi-peak adapter](baselines/mc_stereo.py) uses a signed, single-group correlation volume. Top-k sampling stays in plane coordinates. The motion encoder input is multiplied by `192/(2D)` to retain its original scale. Subtract `D/4` before convex upsampling. |
| DLNR | [Two-pass adapter](baselines/dlnr.py) predicts the original and horizontally reflected pairs. Restore the left grid and negate the reflected disparity. Choose the lower 5 × 5 mean RGB reprojection error per pixel among in-range matches. Use the smaller magnitude for ties or two invalid candidates. Timing includes both passes. |
| Census and ZNCC | [Window matchers](baselines/classical.py) evaluate integer candidates in [−D, D). Both views need full window support. Textureless or tied matches are invalid. |
| RAFT-Stereo | Its native correlation already spans each row. [The adapter](baselines/models.py) pads D columns before the left image and after the right image. The translated coordinates satisfy `d' = d + D`. Crop the offset columns and return `-flow_x - D`. RAFT retains its all-pairs range. |
| BM and SGBM | Set `minDisparity = -D` and `numDisparities = 2D`. Convert fixed point by dividing by 16 and encode invalid matches as NaN. Ensure image width exceeds `2D + block_size`. |

The discrete cost grids are half-open. Network updates may move a prediction beyond the initial search range. For 640-pixel images choose a smaller D for the OpenCV smoke test, such as 192, and keep its results separate.

```powershell
.\.venv-baselines\Scripts\python.exe -m baselines.run --synthetic --bidirectional --max-disp 32 --methods bm sgbm raft igev mocha --iters 3 --output out/sign_check
```

The generated pair with a +8 px shift is followed by a −8 px pair. The following CPU smoke check used the public weights and the command above. Values are medians of finite pixel predictions, rounded to three decimals. They check sign and scale only.

| GT (px) | BM | SGBM | RAFT | IGEV | MoCha |
| ---: | ---: | ---: | ---: | ---: | ---: |
| +8 | 8.000 | 8.000 | 7.996 | 7.997 | 8.022 |
| −8 | −8.000 | −8.000 | −8.002 | −9.072 | −9.058 |

For all 11 methods use `python -m baselines.check`. The [CPU check](baselines/signed_check_cpu.csv) uses six iterations, D = 32 and medians restricted to finite predictions on the valid reference region. The [checker](baselines/check.py) tests each sign independently. These diagnostics are separate from the five-seed R7 benchmark tables.

## Training and evaluation

The [benchmark runner](baselines/benchmark.py) uses the same fixed manifest for inference and scoring. It records each method's source revision, checkpoint hash and arguments. Use [the dataset commands](baselines/README.md#3-按数据集运行推理和评测) for the Scene Flow, KITTI and SPECK3D presets. The public Scene Flow checkpoints give a single pretrained evaluation. To score fine-tuned runs, pass `--weights-dir checkpoints/baselines/seed0 --custom-weights` and select a new output directory per seed.

The [protocol](results/r7/protocol.json) gives the paper settings and benchmark sizes. R7 reports AdamW on one RTX 4090D with betas (0.9, 0.999), weight decay 0.0001, batch size 4, 256 × 512 crops (height × width), 22 training iterations and 32 inference iterations. SceneFlow pretraining uses 400,000 steps from 0.0002 with polynomial decay. Fine-tuning uses 50,000 steps on KITTI or 80,000 on SPECK3D at 0.0001. The reference seeds are 0 through 4, with the final checkpoint from each run.

### Reference network

- `--architecture r7` selects a three-level ConvGRU with 128 hidden channels per level and radius 4. `--architecture legacy` is the default for compatibility with the LSTM demonstration. Use the same architecture for training and inference.
- GEM operates on each view's four feature maps. Each scale uses a 3 × 3 Gaussian residual, `rfft2` and `irfft2` with a spatial output size, four interpolated frequency maps per channel and per-pixel channel normalization with epsilon 1e−5. The cost volume preserves eight correlation groups for the 3D regularizer.
- The reference implementation uses the frozen [Depth Anything V2 model and depth head](third_party/Depth-Anything-V2/depth_anything_v2/dpt.py). Its 14-pixel patch encoder reads layers 2, 5, 8, 11 for ViT-S/B and 4, 11, 17, 23 for ViT-L. The relative inverse depth output `q_m` is the online or cached prior. [Repository module counts](results/reference_impl/vits_parameters.csv) and [reported configuration totals](results/r7/11_backbones.csv) describe their respective models.
- R7 GAM fits `alpha / max(q_m, 1e-6) + beta` in metres on the finite, projected support. Projection keeps the nearest positive depth. The 128 two-point draws use up to 50,000 evenly sampled correspondences, a 32 FP32 epsilon separation and a threshold of `max(0.05 m, 0.01 × depth range)`. At least 32 correspondences and 32 consensus points are required. The least-squares refit allows either sign of scale. Positive finite fitted depths on the support are projected back to the left view.
- The aligned depth converts back to disparity using the scaled focal length and offset. Both disparity inputs to the shared FIU encoder are divided by `D/4` at quarter resolution. The sigmoid gate multiplies the signed residual and equals one outside support. The default `--no-use-fiu` path records GAM outputs as diagnostics and uses the stereo residual directly. Use `--bypass-gate` for the E/H fixed-weight comparison.
- For the native left prior use `--architecture r7 --prior-view left` with a calibrated `K_left`, `baseline`, image size and disparity offset. This branch fits left-view axial depth directly. Use a left-grid cache or the native left image. The stereo crop and padding apply to the prior as well.
- `--fixed-alignment ALPHA BETA` uses coefficients estimated on training data and held constant for evaluation. For online RGB attenuation, set `--rgb-factor` to 1, 0.75, 0.5, 0.25 or 0 and use separate directories. Each frame records projection coverage, fit support, RANSAC consensus and the last gate mean.
- `--loss-protocol r7` averages over the finite reference mask including signed disparities, uses smooth L1 on the final result and adds the mean absolute error of every upsampled iterate with weight `0.9^(n-i)`. The last iterate enters both terms. In the R7 path the first recurrent update carries gradients to the initial disparity classifier. Later lookups detach their disparity inputs, and fitted GAM coefficients stay detached. `--loss-protocol legacy` selects the original initialization and sequence loss.

### Fusion controls

Use `--architecture r7` on both [training](train_tca.py) and [inference](infer_tca.py) commands. The [revision cited in the response](https://github.com/ChenhuiShen/TCAStereo/tree/9ef0bcdd3292f945a025d28bd36021a078b0ca52) uses complex GEM parameters and a diagnostic GAM path when FIU is disabled. The commands below define reproducible controls for new runs. [Table 10](results/r7/10_modules.csv) preserves the original configuration labels and measurements separately.

| Experiment | Additional options | Effect on the estimate |
| --- | --- | --- |
| Stereo | `--no-use-gem --no-use-gam --no-use-fiu` | Starts at stereo P0 and uses the stereo residual. |
| Stereo with GEM | `--gem-weights real --no-use-gam --no-use-fiu` | Enhances both views before cost construction. |
| GAM diagnostics | `--no-use-fiu --gam-output diagnostic` | Computes the aligned map and support. The first lookup still uses P0. |
| GAM initialization | `--no-use-fiu --gam-output initialize` | Uses the aligned disparity at valid quarter-resolution positions and P0 elsewhere for the first lookup. All iterations use the stereo residual. |
| GAM and FIU | `--gam-output gate` | Starts at P0 and gates each residual using the current and aligned disparities. |
| Fixed gate, inference only | `--gam-output gate --bypass-gate` | Loads the same weights and runs FIU with its output gate set to one, as in the E/H control. |

GEM defaults to enabled. Add `--no-use-gem` to either GAM-only control to isolate GAM from GEM. With `--gam-output auto`, inference restores `initialize` for a checkpoint trained with that route when GAM is on and FIU is off. Otherwise the resolved route is `gate` with FIU, `diagnostic` with GAM alone and `off` with both disabled. With GAM off, supply the stereo images, calibration and training labels as applicable. With GAM on, supply the matching prior view and its geometry. The [control tests](tests/test_fusion_controls.py) vary the prior and support to check which paths change the final disparity.

- **GEM.** Use `--gem-weights real` for four real maps on the nonredundant rFFT grid. The [implementation](core/tca/gem.py) ties opposite vertical frequencies on the DC and horizontal Nyquist columns. Both modes use a 3 × 3 Gaussian with σ = 1. The default `complex` mode keeps the real and imaginary checkpoint tensors. Match the weight layout at inference.
- **ViT and DPT.** The [adapter](core/tca/depth_anything.py) loads the complete prior checkpoint before selecting a prefix. `--prior-blocks 0 1 2 3` reads four zero-based intermediate outputs and retains all transformer blocks up to the last index. DPT resizes, projects and refines these features internally. GAM receives the resulting single-channel cue. FIU receives the projected disparity and support. See [active ViT counts](results/reference_impl/README.md#active-vit-parameters) and [DPT tensor shapes](results/reference_impl/README.md#from-the-prior-to-the-recurrent-update). For an offline prior set the block selection when running [cache_depth_prior.py](cache_depth_prior.py) and pass `mono_depth` in the manifest.
- **Stereo stages.** The default EfficientNetV2 stages use 4, 7, 7, 10, 19 and 25 blocks. `--stereo-repeats 1 1 1 1 1 1` retains the first block in each stage for a shorter model. Training can initialize retained layers from a full stereo checkpoint. Use the matching stage counts and trained weights at inference.
- **Audit trail.** Each `run.json` records the resolved route, GEM layout, stereo stages and online prior blocks. Training writes the step, seed, filename, SHA-256 and final-step flag to `checkpoints.jsonl`. For GAM runs, `*_alignment.json` includes `gam_initialization_changed_pixels` on the quarter-resolution grid. The multi-run scorer compares recorded model settings and online prior hashes within each method before averaging across seeds.

### Training initialization

Run `python -m baselines.weights --methods mocha` for the checksum-verified Scene Flow checkpoint. For a new run, use `--init-mocha checkpoints/baselines/mocha-stereo.pth` in place of `--restore-checkpoint checkpoints/stereo_pretrain.pth` below. The [transfer code](scripts/initialize_stereo.py) checks every target tensor in the retained stereo layers. At the three MCCV scales it sums the original left and right input kernels to initialize a single-view filter. The R7 ConvGRU, context gates and fusion layers start from the local initialization. The transfer record in `run.json` lists the source hash, transferred tensor count, frozen parameter count and fresh modules.

Use a separate output directory for each seed. Checkpoints save the stereo and enabled fusion weights with the prior's identity. Supply the matching frozen prior or its cached predictions at inference. Synthetic demo rows carry `demo_only` through training and scoring.

### One SPECK3D run

This example uses a compatible local stereo initialization, a CUDA environment, R7 projected reference signs and a validity mask that identifies valid zeros. Omit `--include-zero` for files that encode invalid points with zero. Supply `--gt-scale 256` for labels stored at 256 units per pixel. The online prior uses a manifest with `texture`. Use the same reference encoding and mask across methods.

```powershell
.\.venv-tca\Scripts\python.exe train_tca.py --architecture r7 --loss-protocol r7 --manifest data/splits/train.jsonl --restore-checkpoint checkpoints/stereo_pretrain.pth --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth --depth-anything-encoder vitl --image-size 256 512 --batch-size 4 --train-iters 22 --num-steps 80000 --lr 0.0001 --shining --max-disp 512 --gt-convention right-left --include-zero --seed 0 --output-directory checkpoints/tca/seed0
.\.venv-tca\Scripts\python.exe infer_tca.py --architecture r7 --manifest data/splits/val.jsonl --checkpoint checkpoints/tca/seed0/tca_step_0080000.pth --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth --depth-anything-encoder vitl --shining --max-disp 512 --valid-iters 32 --seed 0 --device cuda:0 --output-directory out/seed0/tca
.\.venv-baselines\Scripts\python.exe -m baselines.run --manifest data/splits/val.jsonl --methods mocha --bidirectional --max-disp 512 --gt-convention right-left --include-zero --iters 32 --warmup 1 --device cuda:0 --weights-dir checkpoints/baselines/seed0 --custom-weights --output out/seed0/stereo
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --manifest data/splits/val.jsonl --predictions tca=out/seed0/tca mocha=out/seed0/stereo/mocha --gt-convention right-left --include-zero --strict --seed 0 --output out/seed0/scores
```

Place the corresponding fine-tuned baseline at `checkpoints/baselines/seed0/mocha-stereo.pth`. For a check with the official Scene Flow checkpoint use the default weights directory and integrity check. Additional methods can supply `frames.jsonl` in prediction order with absolute `left`, `right` paths and an `output` path to one float32 H × W NPY prediction relative to the method directory.

### Scoring and run records

[Scoring](scripts/evaluate.py) checks order, frame counts and matching paths. The inference run ID links each frame to its run. Use separate directories for baseline and TCAStereo outputs, with a unique prediction file distinct from the GT and mask for each frame. Each frame is scored at reference resolution including values beyond the search range. Padding is removed before saving predictions. The baseline runner restores disparity using the original-to-inference width ratio.

- `--strict` requires finite predictions on every reference-valid pixel. EPE divides summed absolute error by the number of scored pixels. Bad1, Bad2 and Bad3 count strict threshold exceedances over all valid reference pixels. In coverage reporting mode, nonfinite predictions count as Bad failures and EPE uses finite predictions. Each domain records its coverage.
- B-EPE uses the union of **both endpoints** of finite, reference-valid horizontal or vertical neighbors with a disparity jump strictly greater than 3 px. Each boundary pixel counts once. Masks are undilated. Empty boundary frames contribute zero pixels and zero error to the pooled totals, with a blank frame score and an explicit count.
- `frames.csv`, `scenes.csv` and `summary.csv` carry the error sums, valid counts and finite prediction counts on both domains. `run.json` records the code revision, parameter counts and configuration and checkpoint hashes. `evaluation.json` links the prediction directories to the scored reference and manifest hashes. `--seed` in evaluation identifies the training run. The inference seed controls RANSAC.
- Online TCAStereo timing covers the synchronized model call including prior extraction and alignment. Baseline timing covers preprocessing, inference, transfers and size restoration. Use the same timing boundaries and warmup for latency comparisons.

For a five-run study, repeat the commands with independent seeds 0 through 4 and their corresponding weights and directories. The following example pairs TCAStereo with MoCha. Change the method names and directories to score another pair.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --runs out/seed0/scores out/seed1/scores out/seed2/scores out/seed3/scores out/seed4/scores --paired tca mocha --output out/five_runs
```

`mean_std.csv` gives the mean and sample SD of run scores (divisor 4 for five runs). `scene_seed_results.csv` retains each method, seed and scene. `scene_deltas.csv` averages paired differences across runs before weighting scenes equally. `scene_bootstrap.json` contains the paired scene intervals for this comparison. The [reported Table 7 comparison](results/r7/07_scene_deltas.csv) pairs TCAStereo with Selective-IGEV.

## Reference analysis

For measured scanner points, follow the [marker registration and reprojection guide](results/r7/REFERENCE.md) to build a reference manifest. For KITTI-2012 and KITTI-2015, use the [separate local validation protocol](results/r7/KITTI.md).

Run `python -m scripts.reference_analysis --grid` for the ordered list of 36 settings. Use `python -m scripts.reference_analysis --manifest data/references.jsonl --output out/reference` to analyze exported disparities. The default reference convention is `right-left`. Each line can select the independent reconstruction, SGM map, perturbations and fixed predictions for that frame.

```json
{"scene_id":"example_A","disparity":"proj.npy","mask":"valid.png","independent":"ind.npy","sgm":{"disparity":"sgm.npy","convention":"left-right"},"predictions":{"tca":"tca.npy","comparison":"comparison.npy"}}
```

- A reference field accepts a path or an object with `disparity`, optional `mask`, `scale` and `convention`. For sensitivity analysis add `perturbations` as an array of 36 such entries in grid order. Predictions use `left-right` in pixels.
- `agreement.csv` pools residuals on each reference pair's common valid domain and computes the linear P95 of absolute residuals using temporary disk space. `joint_coverage.csv` records the intersection across the original and all perturbations. `domains.csv` records separate pixel and boundary denominators for each band.
- For reference replacement, fixed predictions are scored on the shared domain using the projected boundary restricted to that domain. `screening.csv` applies SGM Bad3 above 5% on jointly valid pixels. Use `subset` set to `rejected` for previously screened pairs. `scores.csv` reports group results by method. [Table 3](results/r7/03_screening.csv) uses pair counts to combine the two reference groups.
