# 双目对比算法测试

五种算法共用 [测试入口](run.py)，输入同一批已完成极线校正的左右图。可以直接复用 TCAStereo 的 JSONL 清单。对比算法只读取双目图、视差真值和可选掩码，忽略第三相机、RT 和单目先验。三目模型仍使用 [infer_tca.py](../infer_tca.py)。

## 1. 部署

在仓库根目录执行。推荐使用 64 位 Python 3.12，脚本接受 Python 3.9–3.12。首次安装深度模型需要 Git 和网络。若从 GitHub 下载的是源代码压缩包，请通过 Git 克隆仓库以保留子模块信息。

```powershell
git clone -b main https://github.com/ChenhuiShen/TCAStereo.git
cd TCAStereo
python scripts/setup_baselines.py --backend cpu
```

已有该分支的本地副本时只需执行最后一行。[部署脚本](../scripts/setup_baselines.py) 创建独立环境 `.venv-baselines`，安装依赖，按仓库固定版本初始化三个子模块，下载并校验权重，执行 `pip check` 和合成图测试。它对每个方法检查 8 像素平移，要求有效预测覆盖率至少 60% 且平均绝对误差至多 1 像素。该测试用于发现部署、视差方向和尺度问题。

| 部署参数 | 用途 |
| --- | --- |
| `--backend opencv` | 默认选项。只装 BM、SGBM 依赖，无需子模块和权重 |
| `--backend cpu` | 五种方法，深度模型使用 CPU |
| `--backend cu126` 或 `--backend cu128` | 五种方法，安装相应的 [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280) CUDA 构建，需要兼容的 NVIDIA 驱动。测试命令加 `--device cuda:0` |
| `--skip-weights` | 在上述深度环境中跳过权重下载，仅检查 BM、SGBM。可稍后按需下载单个模型 |

下面的命令使用环境内的 Python。在 PowerShell 中执行 `.\.venv-baselines\Scripts\Activate.ps1`，在 Linux 中执行 `source .venv-baselines/bin/activate`。如果 PowerShell 禁止激活脚本，直接将下文的 `python` 换成 `.\.venv-baselines\Scripts\python.exe` 即可。

## 2. 快速测试

### 双向视差

使用 `--bidirectional --max-disp 32` 测试已知的 +8 和 −8 像素位移。这里双向指左图同一坐标系内的正负视差，输出单张有符号视差图。

```powershell
python -m baselines.run --synthetic --methods bm sgbm raft igev mocha --bidirectional --max-disp 32 --iters 3
python -m baselines.run --manifest data/splits/val.jsonl --methods bm sgbm raft igev mocha --bidirectional --max-disp 192 --iters 32 --output out/signed
```

BM 和 SGBM 使用从 −D 开始的 2D 个视差候选。IGEV 和 MoCha 在 1/4 尺度构建正负代价体，修改视差期望和查找原点。RAFT 将左图向右平移 D 像素，推理后裁回左图并减去 D。默认使用各算法的 Scene Flow 预训练权重。带符号模式无需再指定 `--min-disp` 或 `--num-disp`。详见[复现协议和评测命令](../REPRODUCIBILITY.md#signed-disparity)。

快速验证可运行带真值的合成测试。第一条适用于最小 OpenCV 环境，第二条需要完整环境。

```powershell
python -m baselines.run --synthetic --methods bm sgbm --num-disp 32
python -m baselines.run --synthetic --methods bm sgbm raft igev mocha --num-disp 32 --iters 3
```

[示例清单](../configs/baselines.example.jsonl) 使用 IGEV 子模块中的 Motorcycle、PlaytableP 两组图。下面的命令限制推理宽度和迭代数，适合 CPU 快速验证。这组清单用于检查预测和耗时。

```powershell
python -m baselines.run --manifest configs/baselines.example.jsonl --methods bm sgbm raft igev mocha --max-width 224 --num-disp 64 --iters 3
```

### 分别运行每个方法

使用同一组输入，便于检查单个模型和依赖。将示例路径换成自己的图片即可测试单对数据。可选 `--gt data/disp.pfm`。

```powershell
$L = "third_party/IGEV/IGEV-Stereo/demo-imgs/Motorcycle/im0.png"
$R = "third_party/IGEV/IGEV-Stereo/demo-imgs/Motorcycle/im1.png"
python -m baselines.run --methods bm    --left $L --right $R --max-width 224 --num-disp 64
python -m baselines.run --methods sgbm  --left $L --right $R --max-width 224 --num-disp 64
python -m baselines.run --methods raft  --left $L --right $R --max-width 224 --iters 3
python -m baselines.run --methods igev  --left $L --right $R --max-width 224 --iters 3
python -m baselines.run --methods mocha --left $L --right $R --max-width 224 --iters 3
```

只安装 OpenCV 时可用自己的左右图，或先执行 `git submodule update --init -- third_party/IGEV` 获取上面的示例图片。

## 3. 用自己的数据评测

创建 `data/test.jsonl`，每行一条记录。相对路径以清单所在目录为基准。左右图尺寸需一致，可使用 8 位灰度散斑图或 RGB 图。

```jsonl
{"left":"left/0001.png","right":"right/0001.png","disparity":"gt/0001.pfm","mask":"valid/0001.png"}
{"left":"left/0002.png","right":"right/0002.png","disparity":"gt/0002.npy"}
{"left":"left/0003.png","right":"right/0003.png"}
```

```powershell
python -m baselines.run --manifest data/test.jsonl --methods bm sgbm raft igev mocha --iters 32 --warmup 1 --device cuda:0 --output out/comparison-01
```

- CPU 环境省略 `--device cuda:0`。不同深度算法依次在独立进程中运行，避免同名 `core` 等包冲突。
- 所有视差采用左图坐标，单位为像素，`d = x_left - x_right`。脚本对 RAFT 的水平光流取负，对 OpenCV 原始输出除以 16。`disparity` 需要同尺寸、单通道的像素视差真值，支持 PFM、NPY、PNG。米制深度需要先根据标定转换为视差。
- 对于 R7 中投影参考 `x_right - x_left`，使用 `--gt-convention right-left`，仅在读取时转换一次。SPECK3D 深度网络双向范围设为 `--bidirectional --max-disp 512`。BM 和 SGBM 要求宽度大于两倍搜索上界加窗口宽度，640 像素示例可用 `--max-disp 192` 单独运行。
- 整批真值统一除以 `--gt-scale`，默认 1。若 PNG 存的是像素视差乘 256，使用 `--gt-scale 256`。默认过滤非有限值和零值，保留负值。`--include-zero` 可保留零值。若提供 `mask`，仅统计其中有限且大于 0 的位置。
- BM/SGBM 默认 `--min-disp 0 --num-disp 128 --block-size 9`。搜索宽度需为 16 的倍数，窗口边长为 5 到 255 的奇数。未启用 `--bidirectional` 时，IGEV 和 MoCha 的代价体从零视差开始，范围由 `--max-disp 192` 指定，取 32 的正整数倍。请先确认数据的视差方向适用于这些预训练模型。
- 默认按原图尺寸推理。`--max-width` 可等比缩小大图，搜索范围按缩小后的像素设置。输出用最近邻恢复原图尺寸，并按原宽度与推理宽度之比换算视差。真值始终保持原始分辨率。正式横向比较时请统一推理分辨率并记录参数。

## 4. 查看结果

默认每次运行创建 `out/baselines/<时间戳>/`。如果通过 `--output` 指定路径，请使用新目录，避免覆盖上次结果。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次运行的参数 |
| `summary.csv` | 每个方法一行，包含帧数、真值帧数、平均耗时和精度 |
| `<方法>/frames.jsonl` | 逐帧记录输入路径、输出文件名、耗时和误差 |
| `<方法>/000000.npy` | 原图分辨率的 float32 视差，OpenCV 无效位置为 NaN |
| `<方法>/000000.png` | 8 位预览，黑色代表无效值。定量分析请读取 NPY |
| `<方法>/summary.json` | 该方法的汇总数据 |

精度按整批有效真值像素汇总。`coverage_pct` 为其中预测有效的比例，`epe_px` 为预测有效处的平均绝对误差。`bad1_pct`、`bad2_pct`、`bad3_pct` 的分母是全部有效真值像素，预测无效或绝对误差严格大于对应阈值均计为错误。没有真值的帧只计入帧数和耗时。`mean_ms` 包含图像预处理、推理、设备传输和尺寸恢复，排除读写文件、模型加载及首对图上的 `--warmup` 次预热。

`b_epe_px` 按 R7 表 6 计算。对有效参考视差检查水平和垂直相邻像素，差值绝对值严格大于 3 px 时取两端点的并集。`boundary_pixels`、`boundary_error_sum_px` 和 `boundary_coverage_pct` 分别记录边界像素数、绝对误差和与覆盖率。详见[多种子评测](../REPRODUCIBILITY.md#scoring-and-run-records)。

## 5. 权重与离线检查

默认权重目录为 `checkpoints/baselines/`。网络受限时可从以下入口手动下载，按表中名称放置。自动下载和推理时均按 [weights.py](weights.py) 中记录的 SHA-256 校验。

| 方法 | 文件名 | 上游下载入口 |
| --- | --- | --- |
| `raft` | `raftstereo-sceneflow.pth` | [RAFT-Stereo](https://drive.google.com/drive/folders/1booUFYEXmsdombVuglatP0nZXb5qI89J) |
| `igev` | `sceneflow.pth` | [IGEV-Stereo](https://drive.google.com/file/d/16e9NR_RfzFdYT5mPaGwpjccplCi82C2e/view) |
| `mocha` | `mocha-stereo.pth` | [MoCha-Stereo](https://github.com/ZYangChen/MoCha-Stereo/releases/tag/MoCha-Stereo-V1) |

```powershell
python -m baselines.weights --methods igev
python -m baselines.weights --check-only --methods igev
python -m unittest discover -s tests -p "test_baselines.py" -v
```

省略 `--methods` 时下载或校验全部三份权重。自训练权重可按同样文件名另存一处，在推理命令追加 `--weights-dir path/to/my_weights --custom-weights`。该选项跳过官方文件的哈希匹配，仍严格检查模型参数名和形状。
