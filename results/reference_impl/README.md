# Model parameters and inference cost

## Counts in the submitted paper

[Table 4](../r7/04_sceneflow.csv) transcribes the SceneFlow comparison. Use its [parameter definitions](../r7/parameter_scope.csv) to compare entries with the same counting convention. The table below follows the submitted R7 response to Reviewer 3, comment 2, pp. 2–3. All values are millions of parameters. The comparison uses no parameter ranking.

| Table 4 method | Table 4 entry | Meaning of entry | Trainable | Frozen | Total |
| --- | ---: | --- | ---: | ---: | ---: |
| MonSter | 53.38 | Trainable | 53.38 | — | — |
| DEFOM-Stereo | 47.30 | Trainable | 47.30 | — | — |
| TCAStereo, ViT-L | 46.10 | Total | 17.05 | 29.05 | 46.10 |

The two baseline entries use the trainable counts identified in the response. In the CSV, `as_reported` preserves the other methods' original entries without assigning them to either category. The response also describes a separate MonSter efficiency analysis. Its total belongs to that analysis.

For TCAStereo, the frozen portion includes the frozen stereo backbone and the retained prior layers. Section 4.2 counts executed frozen layers in inference cost. [Table 10](../r7/10_modules.csv) and [Table 11](../r7/11_backbones.csv) give 203.2 G FLOPs for the ViT-L configuration. Table 11 names the source backbones for selected prior components and gives totals of 17.31 M for ViT-S, 25.60 M for ViT-B and 46.10 M for ViT-L.

## Active ViT parameters

For the paper's prior contribution, the R7 response (p. 2) counts the retained ViT layers executed during inference, including frozen weights. [Table 11](../r7/11_backbones.csv) reports whole-model totals. A ViT label describes the source encoder. The following measurements use the **public Depth Anything V2 configuration** for each encoder.

| Public encoder | Output blocks (zero-based) | Parameters in those blocks | Other executed blocks | Other active ViT weights | **Active ViT** | Active DPT head |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ViT-S | 2, 5, 8, 11 | 7,100,928 | 14,201,856 | 753,408 | **22,056,192** | 2,654,657 |
| ViT-B | 2, 5, 8, 11 | 28,357,632 | 56,715,264 | 1,506,816 | **86,579,712** | 10,595,137 |
| ViT-L | 4, 11, 17, 23 | 50,393,088 | 251,965,440 | 2,009,088 | **304,367,616** | 29,766,849 |

The [CSV](vit_active.csv) lists executed block indices and exact counts. `vit_active` sums the three ViT columns to its left. It excludes the DPT head, stereo extractor, GEM and recurrent modules. `prior_active` adds the DPT head. A parameter counts once when its tensor participates in a forward operation, even if a shared layer runs repeatedly. Activation tensors and batch size contribute zero parameters.

Run these commands in the [TCAStereo environment](../../INFERENCE.md). The first traces the default S, B and L graphs. The second measures an example ViT-S prefix for new experiments.

```powershell
python -m scripts.profile_vit --output out/vit_active.csv
python -m scripts.profile_vit --encoder vits --prior-blocks 0 1 2 3 --output out/vits_first_four.csv
```

The [script](../../scripts/profile_vit.py) runs the actual DINOv2 and DPT forward code on PyTorch meta tensors (shape only, input 1 × 3 × 112 × 224). It records distinct parameter objects seen by ATen operators. This traces the unmasked inference path without downloading weights. The [default](vits_profile.json) and [four-block](vits_shallow.json) ViT-S profiles also run real CPU tensors with the official frozen checkpoint. Their `active_prior` records match the corresponding traces.

For example, extracting ViT-S outputs from blocks 2, 5, 8 and 11 executes blocks 0–11. Using blocks 0–3 executes four blocks and reduces the active ViT count to 7,854,336. In both cases the patch embedding, class token, positional embedding and final normalization participate. The mask token stays idle for an unmasked image. For width `d`, one bundled S/B/L block has `12d² + 15d` parameters. The remaining active ViT tensors contribute `1962d` with the bundled 518 px positional grid. The [tests](../../tests/test_profile_tca.py) independently check these counts.

## Profile the public implementation

The [ViT-S parameter inventory](vits_parameters.csv) and [CPU forward profile](vits_profile.json) describe the repository model. Its feature extractor contains 81,076,032 parameters and the complete frozen Depth Anything V2 Small prior contains 24,785,089. The feature extractor alone exceeds the Table 11 ViT-S total. Use the repository measurements for this architecture and the Table 11 records for the paper configurations.

Run from the project root in the [inference environment](../../INFERENCE.md) with the ViT-S checkpoint installed. Each command creates a new file. The profile records the prior SHA-256, architecture settings, input dimensions, layer shapes and PyTorch version.

```powershell
python -m scripts.run_record --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --output out/vits_parameters.csv
python -m scripts.profile_tca --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --output out/vits_profile.json
python -m scripts.profile_tca --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --gem-weights real --output out/vits_real.json
python -m scripts.profile_tca --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --gem-weights real --prior-blocks 0 1 2 3 --output out/vits_prefix.json
python -m scripts.profile_tca --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --gem-weights real --prior-blocks 0 1 2 3 --stereo-repeats 1 1 1 1 1 1 --output out/vits_shallow.json
```

The [profiler](../../scripts/profile_tca.py) executes one R7 evaluation pass with a batch of one synthetic 128 × 64 triplet, the [capture calibration](../../configs/capture/README.md) scaled to the input, a signed disparity bound of 32 px and two recurrent iterations. The online prior runs on a 224 × 112 image. The stereo network uses seeded initialization. Pass `--checkpoint` with a compatible R7 checkpoint to profile its weights. These measurements describe computation on synthetic inputs. Use [evaluation](../../REPRODUCIBILITY.md#training-and-evaluation) for accuracy measurements.

### CPU measurements

Each row comes from one of the four profile commands above with PyTorch 2.8.0+cpu. The block indices select four intermediate outputs. The last index determines how many consecutive blocks run starting from block 0. The default stereo stages use 4, 7, 7, 10, 19 and 25 blocks. The last row keeps only the first block in each stage.

| GEM | ViT-S taps | Stereo stages | GEM parameters | Prior parameters | Registered total | Supported FLOPs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Complex | 2, 5, 8, 11 | Default | 8,958,468 | 24,785,089 | 125,990,093 | 30,988,008,448 |
| Real | 2, 5, 8, 11 | Default | 8,294,916 | 24,785,089 | 125,326,541 | 30,988,008,448 |
| Real | 0, 1, 2, 3 | Default | 8,294,916 | 10,583,233 | 111,124,685 | 27,131,333,632 |
| Real | 0, 1, 2, 3 | One block each | 8,294,916 | 10,583,233 | 36,699,629 | 20,565,437,440 |

The [shorter model profile](vits_shallow.json) records 6,650,976 parameters in the feature extractor and 24,160,364 trainable plus 12,539,265 frozen across the full model. This is a new control for measuring the effects of layer selection. All four rows use the public model's DPT head and stereo update network.

`registered` counts each distinct PyTorch parameter once. `used` counts distinct registered parameter tensors passed to ATen operations during the measured forward pass. It counts a whole parameter tensor when an operation accesses it. Both groups split weights by `requires_grad`. When a forward pass supplies a cached `mono_depth`, loaded prior parameters remain registered while the prior contributes zero used weights and zero forward FLOPs. Cache creation is a separate computation. For the default configuration the registered count comprises 24,823,916 trainable and 101,166,177 frozen parameters. The forward pass uses 125,796,980 parameters.

`supported_flops` sums the operators covered by PyTorch's `FlopCounterMode`. The saved profile counts convolution, matrix multiplication with bias and batched matrix multiplication, using two operations per multiply-add. This scope excludes FFTs, pointwise operations, interpolation and indexing. That explains why the two GEM variants have identical counts with the same prior. Use the global operator breakdown for the total. Nested module figures overlap their parents, and operations outside child modules also contribute to the total.

### From the prior to the recurrent update

In the default profile, the four DPT head resize layers produce maps with shapes 48 × 32 × 64, 96 × 16 × 32, 192 × 8 × 16 and 384 × 4 × 8 (channels × height × width). Each scratch projection maps its input to 64 channels. Refinement combines these features from coarse to fine to predict a single inverse-depth cue. The adapter resizes the cue to the texture grid. GAM aligns this cue and projects the resulting prior to the left view. FIU applies its shared encoder to the aligned disparity and the current stereo estimate at each iteration.

The `fiu.encoder` record contains 11,937 unique parameters and four calls for two iterations. All four calls contribute to its 48,365,568 supported FLOPs. The `tensor_shapes` field lists the measured resize, projection and refinement outputs with batch dimension first.
