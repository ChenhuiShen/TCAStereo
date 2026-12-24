# TCAStereo 三目推理

在项目根目录运行。安装需要 64 位 Python 3.9–3.12，已在 Windows、Python 3.12、CPU 上测试。三目推理使用仓库内的 `core/`、`nets/` 和 Depth Anything V2 源码，无需初始化对比算法的 Git 子模块。

## R7 推理入口

[实验参数](results/r7/protocol.json)和[论文表格](results/r7/README.md)按最新稿整理。[实拍标定样例](configs/capture/README.md)给出了内参、左相机到纹理相机的 RT 以及参考像素统计。

- 使用 R7 三层 ConvGRU 和视差门控时，将训练与推理入口同时设为 `--architecture r7`。三目模型使用 `--prior-view texture`，SPECK3D 配置为 `--shining --max-disp 512 --valid-iters 32`。
- 原生左图先验使用 `--architecture r7 --prior-view left`，提供左相机内参、基线和主点差。SceneFlow、KITTI 使用 `--no-shining --max-disp 192`。缓存保存 Depth Anything V2 的原始相对逆深度。
- `--bypass-gate` 让每一步门控恒为 1，复用完整权重。`--rgb-factor 0.5` 将在线第三相机输入亮度乘以 0.5。`run.json` 保存配置与权重校验值，各帧 `*_alignment.json` 保存拟合点数、内点数、投影覆盖率与末次门控均值。

[训练、推理及评测命令](REPRODUCIBILITY.md#one-speck3d-run)可直接按数据路径调整。以下合成演示使用默认 `legacy` 分支。

## 一条命令完成安装与演示

```powershell
python scripts/setup_tca.py --backend cpu --encoder vits --demo
```

脚本创建 `.venv-tca`，安装 [推理依赖](requirements-inference.txt)，运行 `pip check`，下载并校验官方 ViT-S 与 MoCha-Stereo 权重。首次运行需要网络。部署脚本会先用临时随机参数检查输入输出和投影，再用仓库附带的融合权重运行独立的合成演示。`xFormers not available` 提示表示使用 PyTorch 注意力实现。

- 使用 NVIDIA GPU 时可选 `--backend cu126` 或 `--backend cu128`，具体取决于驱动支持。在线单目模型可选 `--encoder vits`、`vitb` 或 `vitl`。ViT-L 的显存和内存需求较高。
- 已有正式模型和离线单目缓存时，只需 `python scripts/setup_tca.py --backend cpu`。如果还要跳过合成自检，加 `--install-only`。
- 下文使用 PowerShell。在 Linux 下将 `.\.venv-tca\Scripts\python.exe` 换成 `./.venv-tca/bin/python`。已激活该环境时可直接使用 `python`。

## 演示权重和验证

[融合权重](weights/tca_synthetic_demo.pth) 只包含 GEM、FIU 参数。在固定双目主干的情况下，用合成双平面散斑数据做了 **8 步** SGD 更新。GAM 使用几何投影和 RANSAC，无需学习权重。演示使用 MoCha-Stereo 的 Scene Flow 权重初始化兼容层，对三个 MCCV 卷积沿输入通道拆分求和，省略原模型的 REMP 头。演示使用非负视差和 192 像素搜索范围。

**该权重仅供验证流程。** 样例的单目先验由合成场景几何加噪生成。样例用于检查文件读写、相机变换和融合流程。演示输出的 JSON 中有 `"demo_only": true`。

安装时加 `--demo` 会生成以下文件。

| 路径 | 用途 |
| --- | --- |
| `checkpoints/baselines/mocha-stereo.pth` | 官方双目初始化权重 |
| `checkpoints/tca/tca_synthetic_demo_full.pth` | 本地生成的完整三目演示权重，约 417 MB，包含主干和融合模块 |
| `out/tca_demo/demo.jsonl` | 可复用样例清单，同目录有图像、合成先验、标定、外部 RT 和真值 |
| `out/tca_demo/results/` | 样例推理结果 |

重新组装完整模型并运行，或直接用小权重加已下载的主干运行。

```powershell
.\.venv-tca\Scripts\python.exe -m scripts.demo_tca
.\.venv-tca\Scripts\python.exe infer_tca.py --manifest out/tca_demo/demo.jsonl --checkpoint weights/tca_synthetic_demo.pth --no-shining --max-disp 192 --valid-iters 4 --device cpu --output-directory out/tca_demo/direct
```

要复现短训练并另存自己的演示权重，可执行 `.\.venv-tca\Scripts\python.exe -m scripts.demo_tca --fit-steps 8 --fusion out/retrained_demo.pth`。每次执行 `scripts.demo_tca` 会重新生成演示样本、完整演示模型和结果。

## 使用第三相机在线推理

先准备经过极线校正、尺寸一致的左右图和同步的第三相机图片。输入可以是 8 位灰度或 RGB。第三相机可使用不同分辨率。将 [标定模板](configs/calibration.example.json) 和 [外参模板](configs/rt_left_to_texture.example.json) 复制到自己的数据目录并填写实测参数。

下面这条命令可在完成一键演示后直接运行。它使用真实的 Depth Anything V2 Small 模型从第三张图在线生成先验。换成自己的数据时修改五个输入路径。

```powershell
.\.venv-tca\Scripts\python.exe infer_tca.py `
  --left out/tca_demo/left.png --right out/tca_demo/right.png `
  --texture out/tca_demo/texture.png `
  --calibration out/tca_demo/calibration.json --rt out/tca_demo/rt.json `
  --checkpoint checkpoints/tca/tca_synthetic_demo_full.pth `
  --no-shining --max-disp 192 --valid-iters 4 `
  --depth-anything-encoder vits --depth-anything-input-size 98 `
  --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vits.pth `
  --device cpu --output-directory out/tca_online
```

用于正式数据时，将 `--checkpoint` 切换到训练得到的完整 TCAStereo 权重，按训练设置匹配 `--shining`、`--max-disp`、编码器和网络参数。小图示例把单目输入短边设为 98，常规默认值为 518，默认迭代 32 次。GPU 使用 `--device cuda:0`，可选 `--mixed-precision`。完整推理权重已经包含特征提取器，无需另外准备 EfficientNet 文件。加载时逐项核对启用模块的参数。冻结的单目模型单独提供。

## 多帧推理与缓存

在项目根目录按场景生成第三相机缓存。命令使用已经下载的 ViT-S 权重。

```powershell
.\.venv-tca\Scripts\python.exe cache_depth_prior.py --images "data/S01/rgb/*.png" --encoder vits --checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --prior-view texture --device cpu --output-directory cache/S01/rgb
```

同名图片请分场景保存。每份 `.npy` 旁边的 `.npy.json` 记录视角、模型层号、输入尺寸和校验值，移动时请一起保留。左视角缓存需要用左图和 `--prior-view left` 生成，分辨率必须等于未填充的左图。旧缓存若与第三相机图片同时出现在清单里，使用左视角前需核实来源并在对应行填写 `"mono_view":"left"`。

`--manifest` 可读取训练清单，不要求 `disparity`。每行一个 JSON 对象，行内相对路径以清单目录为基准。在线推理需要 `texture`，使用 `mono_depth` 时可省略第三相机原图。缓存须覆盖第三相机完整视野，支持单通道 NPY、标准 PFM 和图像。若同时提供原图和缓存，会采用缓存并对齐到原图尺寸。

```jsonl
{"left":"left/001.png","right":"right/001.png","texture":"rgb/001.png","calibration":"calibration.json","rt":"rt.json"}
{"left":"left/002.png","right":"right/002.png","mono_depth":"cache/002.npy","calibration":"calibration.json","rt":"rt.json"}
```

```powershell
.\.venv-tca\Scripts\python.exe infer_tca.py --manifest data/test.jsonl --checkpoint checkpoints/tca/tca_synthetic_demo_full.pth --no-shining --max-disp 192 --depth-anything-encoder vits --depth-anything-checkpoint checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --output-directory out/batch
```

也可使用 `--left "left/*.png" --right "right/*.png" --mono-depth "cache/*.npy"` 配合全局 `--calibration`、`--rt` 和 `--checkpoint`。通配符按文件名排序后逐项配对，数量必须相同。文件名或采集顺序不一致时请用清单明确对应关系。批量结果带序号，避免同名图片互相覆盖。每次推理建议使用新目录。同一目录内的逐帧报告必须与 `run.json` 的运行编号一致，评测工具会拒绝混用不同轮次的输出。

## 如何读结果

- `*_disparity.npy` 和 `*.pfm` 保存最终左图像素视差。`*_depth_m.npy` 保存左相机坐标系下的最终光轴深度，单位为米。`*_valid.png` 白色为可换算的像素，黑色对应深度值 0。该掩码只反映几何有效性。
- `*_aligned_depth.npy` 保存 GAM 对齐后投影到左图的单目先验。其余深度、视差 PNG 仅供预览。`*_alignment.json` 记录输入路径、耗时、有效比例、对齐参数和投影覆盖率。
- 最终深度按 `Z = fx * baseline_m / (disparity_sign * (d - disparity_offset))` 计算。按标定分辨率填写偏移，输入宽度改变时自动等比缩放。外参的默认方向为左相机到第三相机。反向 RT 文件填 `"direction":"texture_to_left"`，或显式指定 `--rt-direction texture_to_left`。检查 `translation_unit` 和 `length_unit`。若 GAM 覆盖率为零，检查视差符号、RT 方向和相机重叠区域。
- 可执行 `.\.venv-tca\Scripts\python.exe -m unittest discover -s tests -v` 运行单元测试。
