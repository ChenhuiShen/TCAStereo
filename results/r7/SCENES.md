# SPECK3D scores by scene and training seed

[Scene scores](scene_seed_scores.csv) reproduce Tables R4.1a and R4.1b of the R7 author response, pp. 19–20 (submission PDF pp. 22–23). Each row gives five scores and their printed mean in pixels. The 84 rows cover 21 held-out scenes, two methods and two metrics. `seed_0` through `seed_4` identify training runs.

From the repository root, run the following with Python 3.10 or later.

```sh
python -m scripts.verify_scene_seeds
```

The [checker](../../scripts/verify_scene_seeds.py) uses decimal arithmetic to average all five scores for each scene, method and metric. It verifies the 84 means, checks each seed's equal-weight average across scenes against the last rows of both response tables, then compares all 42 signed differences with [Table 7](07_scene_deltas.csv). For an exact check against the combined submission, including every source score and the mean rows, run

```sh
python -m pip install pypdf==6.21.4
python -m scripts.verify_scene_seeds --paper "path/to/PR-D-26-02417_R7.pdf"
```

## Reading the paired differences

For each metric, subtract the Selective-IGEV five-run mean from the TCAStereo five-run mean. Negative values favor TCAStereo.

| S01 metric | Selective-IGEV mean (px) | TCAStereo mean (px) | Difference (px) |
| --- | ---: | ---: | ---: |
| EPE | 0.5499 | 0.5078 | −0.0421 |
| B-EPE | 1.1707 | 1.0946 | −0.0761 |

[Table 6](06_speck3d.csv) pools errors by valid pixel count within each run, using boundary pixels for B-EPE. Table 7 gives every scene equal weight. The [paired bootstrap](README.md#paired-scene-comparison) samples these 21 scene differences together for EPE and B-EPE, holding the five-seed means fixed. To recompute its intervals with NumPy, run `python -m scripts.verify_r7 --deltas results/r7/07_scene_deltas.csv`.
