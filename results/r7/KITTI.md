# Local KITTI validation

[Table 5](05_kitti.csv) contains the R7 aggregate results for the labeled KITTI training sets partitioned with split seed 42. The [split table](dataset_splits.csv) records 39 validation pairs for KITTI-2012 and 40 for KITTI-2015. The [local evaluator](../../scripts/evaluate_kitti.py) scores one new run using exactly the IDs in a supplied JSONL manifest.

## Validation manifest

Create a separate UTF-8 file for each year. Each line identifies one labeled validation pair. Resolve paths relative to the manifest. Replace the illustrative ID and paths below with those of the validation sample.

KITTI-2012 example

```json
{"id":"example","split":"val","gt_noc":"training/disp_noc/example.png","gt_all":"training/disp_occ/example.png","prediction":"predictions/example.npy"}
```

KITTI-2015 example

```json
{"id":"example","split":"val","gt_noc":"training/disp_noc_0/example.png","gt_all":"training/disp_occ_0/example.png","foreground":"training/obj_map/example.png","prediction":"predictions/example.npy"}
```

Supply full-resolution, left-minus-right disparities in pixels. The evaluator reads floating-point NPYs directly and divides unsigned 16-bit KITTI PNG values by 256. Each input map must have one H × W channel on the original image grid. The KITTI-2015 foreground mask uses positive object labels for foreground and zero for background.

## Run from the repository root

Use the configured inference or baseline environment. The optional `--paper-counts` flag checks the validation set size for the selected year. The manifest determines membership.

```sh
python -m scripts.evaluate_kitti --year 2012 --manifest data/k12/val.jsonl --paper-counts --output out/k12/run0.json
python -m scripts.evaluate_kitti --year 2015 --manifest data/k15/val.jsonl --paper-counts --output out/k15/run0.json
```

For existing TCAStereo or baseline output directories, replace each `prediction` field with `left` and `right` image paths from inference. Keep the inference order. The shared prediction reader checks those paths against each saved prediction record and verifies TCAStereo inference IDs when present. A direct `prediction` path identifies a standalone array and uses the manifest for provenance. Predictions must be distinct files, separate from the labels and foreground masks.

```sh
python -m scripts.evaluate_kitti --year 2015 --manifest data/k15/val.jsonl --predictions out/k15/tca --output out/k15/tca.json
```

## Score definitions

- `noc` uses valid non-occluded disparities. `all` uses all valid disparities, including occlusions. Ground truth must be finite and positive to count. Every such pixel requires a finite prediction.
- KITTI-2012 Bad3.0 is the percentage of absolute errors greater than 3 px. AvgErr is the mean absolute disparity error in pixels.
- KITTI-2015 D1 counts errors greater than **both** 3 px and 5% of the ground truth. D1-fg uses the foreground subset of each domain. D1-all covers that entire domain.
- The local evaluator sums errors and counts across frames before division. Percentages use the 0–100 scale. A domain with zero valid pixels yields JSON `null`. The JSON file includes the manifest hash, per-frame counts, totals and the four Table 5 metric keys for the selected year. For repeated runs, retain a separate output for each training seed and summarize the run-level metrics using the mean and sample standard deviation.
