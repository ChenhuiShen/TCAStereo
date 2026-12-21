# Calibrated capture example

[Camera parameters](calibration.json) and [external RT](rt_left_to_texture.json) describe the two 1280 × 1024 captures identified by frame numbers 118 and 729. Both calibration exports have identical source hashes. [Reference counts](reference_counts.csv) were computed directly from the two native PFM maps, using finite nonzero pixels and the undilated four-neighbor boundary rule. Signs and extrema follow the stored reference, in pixels. These counts describe the native captures. The [SPECK3D benchmark](../../results/r7/protocol.json) uses a 640 × 512 grid.

| Native frame | Valid pixels | Boundary pixels |
| --- | ---: | ---: |
| 118 | 1,261,441 | 31,008 |
| 729 | 389,453 | 6,044 |

## Coordinate frames

The capture configuration uses millimetres for translations and pixels for focal lengths and principal points. The loader converts lengths to metres. The input stereo pair is rectified. Undistort the texture image with `texture_distortion_opencv` in the order `k1, k2, p1, p2, k3`, keeping `K_texture` for the output. For a different camera setup, export its own intrinsics and transform.

The stereo projection matrices give `B = -P_right[0,3] / P_right[0,0] = 159.926010 mm`. The network uses `d = x_left - x_right`, with infinity offset `cx_left - cx_right = -620.917557 px` at native width. At 640 × 512 the offset becomes −310.458778 px and the focal length becomes 581.448517 px. The baseline and RT translation stay fixed. The loader scales both intrinsics and the offset when passing from the stored dimensions to the input resolution.

For a world-to-camera pose `X_i = R_i X_world + t_i` and a left rectification rotation `R_rect`, the texture transform is

```text
R = R_texture @ R_left.T @ R_rect.T
t = t_texture - R_texture @ R_left.T @ t_left
X_texture = R @ X_rectified_left + t
```

The [converter](../../scripts/convert_capture.py) checks the rectified relative rotation and the signed stereo translation against the right projection matrix. The [depth test](../../tests/test_r7.py) checks the scaled conversion against the stored reprojection matrix Q.

```powershell
python -m scripts.convert_capture --calibration-dir data/capture/calibration --length-unit mm --texture-size 1280 1024 --references data/capture/left_disparity_118.pfm data/capture/left_disparity_729.pfm --output out/capture
```

The input directory contains `camera.json` and `TexCCF_sn3d.txt`. Provide the unit and RGB size of the actual export. For matching captures use `--calibration configs/capture/calibration.json --rt configs/capture/rt_left_to_texture.json` with the inference command.
