# SPECK3D reproduction guide

This guide separates the experimental protocol reported in Sections 4.1–4.3 of *Accurate Depth Estimation with Monocular Prior Fused Tri-Camera Active Stereo for Industrial Applications* from the commands exercised in this repository. All commands run from the repository root. The dataset is optional for the smoke tests.

## Start with a runnable example

Use 64-bit Python 3.9–3.12 and Git. The commands below use PowerShell. On Linux replace `.\.venv-tca\Scripts\python.exe` with `./.venv-tca/bin/python` and do the same for `.venv-baselines`. Each scoring or baseline run needs a fresh output directory.

```powershell
git clone -b feature/stereo-baselines https://github.com/ChenhuiShen/TCAStereo.git
cd TCAStereo
python scripts/setup_tca.py --backend cpu --encoder vits --demo
python scripts/setup_baselines.py --backend cpu
.\.venv-tca\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-baselines\Scripts\python.exe -m baselines.run --manifest out/tca_demo/demo.jsonl --methods bm sgbm raft igev mocha --bidirectional --max-disp 32 --iters 4 --output out/demo_signed
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --manifest out/tca_demo/demo.jsonl --predictions tca=out/tca_demo/results bm=out/demo_signed/bm sgbm=out/demo_signed/sgbm raft=out/demo_signed/raft igev=out/demo_signed/igev mocha=out/demo_signed/mocha --allow-demo --output out/demo_scores
```

Inspect `out/demo_scores/summary.csv`, `scenes.csv` and `frames.csv`. All six methods should score the same 8,192 ground-truth pixels for the single synthetic sample. This checks file formats and metrics. The demo uses a synthetic prior, a positive-only TCAStereo initialization and different search settings for the baselines. Its scores cannot be used for a method ranking. The diagnostic printed by `scripts.demo_tca` excludes the first 20 columns. The shared evaluator scores the whole valid image.

## Code and pretrained weights

| Component | Implementation and weight source | How to obtain it |
| --- | --- | --- |
| TCAStereo | [Network](core/TCAStereo.py), [backbone](core/Speckle_Stereo.py), [GEM](core/tca/gem.py), [GAM](core/tca/gam.py), [FIU](core/tca/fiu.py) | Use [train_tca.py](train_tca.py) with a full compatible stereo initialization. The 80,000-step SPECK3D model is not bundled. |
| Demonstration | [GEM and FIU weights](weights/tca_synthetic_demo.pth), [conversion](core/tca/demo_weights.py), [synthetic training](scripts/demo_tca.py) | `--demo` assembles `checkpoints/tca/tca_synthetic_demo_full.pth` from MoCha-Stereo and eight synthetic training steps. See [exact demo settings](INFERENCE.md). |
| Frozen RGB prior | [Adapter](core/tca/depth_anything.py), [official source](third_party/Depth-Anything-V2), [ViT-L weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) | `python scripts/setup_tca.py --backend cu128 --encoder vitl` installs `checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth`. ViT-S is used for the CPU example. |
| RAFT-Stereo | [Pinned code](third_party/RAFT-Stereo), [Scene Flow](https://drive.google.com/file/d/1WqCGS2DikrBE8Ax0Z52pTtyCLvkt8lR5/view) | `checkpoints/baselines/raftstereo-sceneflow.pth` |
| IGEV-Stereo | [Pinned code](third_party/IGEV), [Scene Flow](https://drive.google.com/file/d/16e9NR_RfzFdYT5mPaGwpjccplCi82C2e/view) | `checkpoints/baselines/sceneflow.pth` |
| MoCha-Stereo | [Pinned code](third_party/MoCha-Stereo), [Scene Flow](https://github.com/ZYangChen/MoCha-Stereo/releases/tag/MoCha-Stereo-V1) | `checkpoints/baselines/mocha-stereo.pth` |
| BM and SGBM | [OpenCV configuration](baselines/models.py) | `python scripts/setup_baselines.py --backend opencv` requires no weights |

Both installers accept `cpu`, `cu126` and `cu128`. The deep baseline installer initializes all three [submodules](.gitmodules). Record `git rev-parse HEAD` and `git submodule status` with results. [Pinned baseline hashes](baselines/weights.py) and [prior hashes](scripts/setup_tca.py) are checked during download. Run `python -m baselines.weights --check-only` for offline verification. The synthetic fusion checkpoint has SHA-256 `7716a046ac3dd97aa7bf79200db8c3e96e085cf1a69946e3da95eb0562661f1e`. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Dataset files

**[Download dataset.rar from Baidu Netdisk](https://pan.baidu.com/s/1w0DNfxQ6qwRQoeb6KXa3zg?pwd=he2j)** · Extraction code **`he2j`**. The scripts do not contact Baidu. Archive contents, names and checksums have not been independently verified. The format below is the loader interface. It makes no assumption about the archive's directory tree.

Section 4.1 describes synchronized IR stereo and RGB captures under nine speckle patterns. The reference geometry was obtained by laser scanning and marker registration, projected into the image plane and checked for consistency with SGM. Scanner registration and the inter-camera RT used at inference have different coordinate frames.

Prepare a UTF-8 `data/index.jsonl` with one synchronized sample per line. Start from [two illustrative rows](configs/speck3d.index.example.jsonl). Replace every example path and identifier with an actual local record. Paths are relative to the index. Absolute paths also work.

| Field | Contract |
| --- | --- |
| `scene_id`, `split` | Stable physical scene ID as a string and its original `train` or `val` label. All repeated views, patterns and frames of one scene share its ID. Optional `pattern_id` is preserved. |
| `left`, `right` | Rectified 8-bit grayscale or RGB stereo views, same size. The paper reports 640 × 512 pixels (width × height). |
| `texture` | Synchronized third-camera image. Preserve its own field of view and corresponding intrinsics. |
| `disparity` | Single-channel left-grid GT in pixels. Use float32 NPY or PFM to preserve negative values. Convert scaled or offset encodings to signed pixel units before training. |
| `mask` | Optional single-channel validity mask, same size as GT. Finite values greater than zero mark valid measurements. |
| `calibration`, `rt` | Per-rig or per-frame files, shared paths allowed. `rt_direction` is an optional explicit direction override. |
| `mono_depth` | Optional cached relative prior on the texture grid. Omit it for online inference and end-to-end timing. Keep training batches uniform with respect to the presence of caches. |

## Scene split

| Section 4.1 | Physical scenes | Stereo pairs |
| --- | ---: | ---: |
| Training | 175 | 26,048 |
| Validation | 21 | 3,230 |
| Total | 196 | 29,278 |

Use the original scene assignment when available. [The splitter](scripts/split_speck3d.py) validates labels, scene separation, repeated stereo and GT file paths, existence of referenced files, calibration and RT. It rebases paths and writes `train.jsonl`, `val.jsonl` and `scenes.json` with per-scene counts, assignment source and input hash. The optional count check compares both scene and frame totals. Equal counts alone cannot authenticate the identities of the held-out scenes.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.split_speck3d --index data/index.jsonl --output data/splits --paper-counts
```

For a **new experiment** with no split labels, omit `split` on all rows. The following fallback orders distinct IDs by SHA-256 of the UTF-8 string `17:<scene_id>` and assigns the first 21 to validation. Seed 17 is a repository example. The actual frame totals can differ. The script refuses to replace existing labels. Report this split separately and preserve the generated `scenes.json`.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.split_speck3d --index data/unlabelled.jsonl --val-scenes 21 --seed 17 --output data/new_split
```

## Calibration and coordinates

[Intrinsics](configs/calibration.example.json) and [RT](configs/rt_left_to_texture.example.json) illustrate the schema. Use measured values for the actual rectified rig. The [loader](core/tca/calibration.py) validates focal lengths and the rigid rotation, converts lengths to metres, inverts reverse RT, rescales intrinsics and adjusts the principal point for padding. Rectification and distortion correction must precede inference.

- `K_left` and `K_texture` are 3 × 3 pinhole intrinsics in pixels. Supply `left_image_size` and `texture_image_size` as [width, height]. The stereo `baseline` is the positive IR camera spacing. It is independent of the norm of the translation to the RGB camera.
- `X_texture = R X_left + t` uses column vectors. Store `R` and `t` or a 3 × 4 / 4 × 4 matrix. Declare `translation_unit` and `length_unit` in `mm`, `cm` or `m`. Set `direction` to `texture_to_left` if the stored transform is reversed.
- `d = x_left - x_right` in the code. The horizontal offset in the paper's Eq. (2), which samples the right feature at `w + offset`, equals `-d`. Convert GT once if it uses the opposite convention. Never take the absolute value of the disparity map.
- `Z_left = fx * baseline_m / (disparity_sign * (d - disparity_offset))`. The offset is the infinity-plane disparity at the reference resolution. Only positive effective denominators above 0.001 px yield depth. This depth validity rule does not remove negative disparity labels from the disparity evaluation.
- [Synthetic calibration](scripts/demo_tca.py) uses focal length 120 px, principal point (63.5, 31.5), a 50 mm stereo baseline, identity rotation and translation (−25, 0, 0) mm. This fixture tests a translated third camera. These numbers apply only to the generated 128 × 64 example.

## Signed disparity

In this code, bidirectional means a signed displacement at each **left** pixel. `--bidirectional --max-disp D` enables the adapters. The baseline CLI requires a positive multiple of 32 for D. Use the same full-resolution D across methods and record it. The examples use D = 192 for real-size inputs. This is a selectable setting, not a recovered experimental value.

| Method | Adaptation |
| --- | --- |
| TCAStereo | `--shining` selects [signed group correlation and regression](core/submodule.py). [Geometry](core/geometry.py) offsets the disparity lookup by the zero plane. |
| IGEV-Stereo and MoCha-Stereo | [Signed cost adapter](baselines/signed.py) replaces the volume, initial expectation and recurrent sampler within each forward pass. At quarter resolution set `M = D / 4`. The 2M planes represent `d_low = -M, ..., M-1`. Plane `i` correlates left column `x` with right column `x - (i - M)`. Unmatched columns receive zeros. The initial estimate is the probability-weighted mean of these signed coordinates. Sampling uses `d_low + M` in the volume and `x - d_low` for all-pairs correlation. |
| RAFT-Stereo | Its native correlation already spans each row. [The adapter](baselines/models.py) pads D columns before the left image and after the right image. The translated coordinates satisfy `d' = d + D`. Crop the offset columns and return `-flow_x - D`. RAFT retains its all-pairs range. |
| BM and SGBM | Set `minDisparity = -D` and `numDisparities = 2D`. Convert fixed point by dividing by 16 and encode invalid matches as NaN. Ensure image width exceeds `2D + block_size`. |

The discrete cost grids are half-open. Network updates may move a prediction beyond the initial search range. Signed support alone does not establish performance on negative disparities.

```powershell
.\.venv-baselines\Scripts\python.exe -m baselines.run --synthetic --bidirectional --max-disp 32 --methods bm sgbm raft igev mocha --iters 3 --output out/sign_check
```

The generated pair with a +8 px shift is followed by a −8 px pair. The following CPU smoke check used the public weights and the command above. Values are medians of finite pixel predictions, rounded to three decimals. They check sign and scale only.

| GT (px) | BM | SGBM | RAFT | IGEV | MoCha |
| ---: | ---: | ---: | ---: | ---: | ---: |
| +8 | 8.000 | 8.000 | 7.996 | 7.997 | 8.022 |
| −8 | −8.000 | −8.000 | −8.002 | −9.072 | −9.058 |

## Training and evaluation

Section 4.2 reports one RTX 4090D, AdamW, betas (0.9, 0.999), weight decay 0.0001, polynomial decay, batch size 4, 256 × 512 crops (height × width), 22 training iterations per forward pass and 32 at inference. Scene Flow pretraining used 400,000 optimizer steps at an initial learning rate of 0.0002. SPECK3D fine-tuning used 80,000 steps at 0.0001. The reported monocular prior was frozen ViT-L. Section 4.1 specifies five independent runs.

The example below assumes a locally supplied compatible full stereo initialization, calibrated manifests and a CUDA installation of both environments. Replace the initialization path and the example seed. Start each training run in a separate output directory. The demo fusion file cannot initialize this training command.

```powershell
.\.venv-tca\Scripts\python.exe train_tca.py --manifest data/splits/train.jsonl --restore-checkpoint checkpoints/stereo_pretrain.pth --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth --depth-anything-encoder vitl --image-size 256 512 --batch-size 4 --train-iters 22 --num-steps 80000 --lr 0.0001 --shining --max-disp 192 --seed 17 --output-directory checkpoints/tca/run1
.\.venv-tca\Scripts\python.exe infer_tca.py --manifest data/splits/val.jsonl --checkpoint checkpoints/tca/run1/tca_step_0080000.pth --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vitl.pth --depth-anything-encoder vitl --shining --max-disp 192 --valid-iters 32 --seed 17 --device cuda:0 --output-directory out/run1/tca
.\.venv-baselines\Scripts\python.exe -m baselines.run --manifest data/splits/val.jsonl --methods bm sgbm raft igev mocha --bidirectional --max-disp 192 --iters 32 --warmup 1 --device cuda:0 --output out/run1/stereo
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --manifest data/splits/val.jsonl --predictions tca=out/run1/tca bm=out/run1/stereo/bm sgbm=out/run1/stereo/sgbm raft=out/run1/stereo/raft igev=out/run1/stereo/igev mocha=out/run1/stereo/mocha --output out/run1/scores
```

The baseline command uses public Scene Flow checkpoints. Supply compatible fine-tuned files under the same filenames with `--weights-dir checkpoints/run1 --custom-weights` for a separate experiment. Keep image resolution, scoring mask and GT encoding identical for each method.

[Scoring](scripts/evaluate.py) checks left/right file order and frame counts before reading raw NPY outputs. Use the same working directory as inference. Tagged train rows and demo predictions are rejected by default. The following rules define the repository evaluation.

- GT validity requires finite, nonzero disparity and a positive finite mask if present. Use `--include-zero` if zero is a valid match. For integer scaled GT specify the same divisor via `--gt-scale` in the baseline and evaluation commands.
- EPE is the mean absolute difference in pixels over valid GT with finite prediction. Coverage is the percentage of valid GT with finite prediction. Compare the two together since sparse predictions can reduce EPE.
- Bad1, Bad2 and Bad3 count absolute errors strictly above 1, 2 and 3 px and include missing predictions as failures. The denominator is all valid GT pixels. Totals pool pixels across frames. `scenes.csv` pools only within each scene. `evaluation.json` records the manifest hash and scoring settings.
- Timing is saved separately in TCAStereo alignment JSON and baseline frame reports. The former times the model call including online prior inference, the latter includes host preprocessing and device copies. Use matched timing boundaries and warmup before making a latency comparison. Cached priors omit online inference.

After five independently trained and evaluated runs on the same manifest, compute the arithmetic mean and sample standard deviation (divisor 4). Preserve the actual seeds, checkpoints and command lines for each run. Distinct folders alone cannot establish independence.

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.evaluate --runs out/run1/scores out/run2/scores out/run3/scores out/run4/scores out/run5/scores --output out/five_runs
```

## Release scope

The code provides a reconstructed stereo backbone, tri-camera inference, a synthetic fixture and five runnable comparison methods. The released local model uses a recurrent LSTM update and preserves the full texture field of view for calibrated projection. The paper describes GRU updates, shared image augmentations, color jitter and gamma correction. These details differ in the supplied implementation.

Table 3 compares MoCha-Stereo, Selective-IGEV, DLNR, MonSter, IGEV++ and DEFOM-Stereo after adaptation and fine-tuning. MoCha-Stereo is the overlapping baseline in this runner. Plain IGEV-Stereo is distinct from Selective-IGEV and IGEV++. The other Table 3 variants and their training patches are outside the current release. The original scene membership, physical rig calibration, exact seeds, final trained weights and per-run logs have not been verified in this repository. The scripts support new experiments and artifact checks. Exact reproduction of the published table requires those records.
