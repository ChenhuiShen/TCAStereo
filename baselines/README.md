# 双目对比算法测试

11 种算法共用 [测试入口](run.py)，输入同一批已完成极线校正的左右图。可以直接复用 TCAStereo 的 JSONL 清单。预测只用已校正的双目图，视差真值与掩码只用于评测。三目模型仍使用 [infer_tca.py](../infer_tca.py)。

## 1. 部署

在仓库根目录执行。推荐使用 64 位 Python 3.12，脚本接受 Python 3.9–3.12。首次安装深度模型需要 Git 和网络。若从 GitHub 下载的是源代码压缩包，请通过 Git 克隆仓库以保留子模块信息。

```powershell
git clone -b main https://github.com/ChenhuiShen/TCAStereo.git
cd TCAStereo
python scripts/setup_baselines.py --backend cpu
```

已有本地副本时只需执行最后一行。[部署脚本](../scripts/setup_baselines.py) 创建独立环境 `.venv-baselines`，安装依赖，按所选方法初始化子模块，下载并校验模型，运行 `pip check` 和[正负视差检查](check.py)。

| 部署参数 | 用途 |
| --- | --- |
| `--backend opencv` | 默认安装 BM、SGBM、Census 和 ZNCC，无需子模块或权重 |
| `--backend cpu` | 默认安装全部 11 种方法，深度模型使用 CPU |
| `--backend cu126` 或 `--backend cu128` | 安装对应的 [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280) CUDA 构建，推理加 `--device cuda:0` |
| `--methods selective igevpp dlnr mcstereo` | 只部署列出的模型，可按需增删 |
| `--skip-weights` | 跳过权重下载，仅对传统方法做自检 |

例如，仅复现四个新增深度模型可用 `python scripts/setup_baselines.py --backend cpu --methods selective igevpp dlnr mcstereo`。使用仓库示例图还需 `git submodule update --init -- third_party/IGEV`。

下面的命令使用环境内的 Python。在 PowerShell 中执行 `.\.venv-baselines\Scripts\Activate.ps1`，在 Linux 中执行 `source .venv-baselines/bin/activate`。如果 PowerShell 禁止激活脚本，直接将下文的 `python` 换成 `.\.venv-baselines\Scripts\python.exe` 即可。

## 2. 快速测试

### 双向视差和自检

`python -m baselines.check` 在完整环境中运行 11 种方法，使用固定随机种子 42、91 × 287 灰度纹理、+8 和 −8 px 位移、D = 32、6 次网络迭代。对每个方向分别从保存的 NPY 重新计算有效真值区域的覆盖率、中位数和 EPE。每帧要求覆盖率至少 60%，中位数误差不超过 2 px，正向 EPE 至多 1 px，负向至多 2 px。可对照 [CPU 实测 CSV](signed_check_cpu.csv)。四个新增网络还提供 [D = 512、32 次迭代的 CPU 检查](signed_check_cpu_d512.csv)。两组检查均使用 Python 3.12、PyTorch 2.8.0+cpu，`OMP_NUM_THREADS` 与 `MKL_NUM_THREADS` 均为 2。表中的真值位移均为 ±8 px，D 表示搜索范围。论文数字见 [R7 表格](../results/r7/README.md)。

```powershell
python -m baselines.check --methods bm sgbm census zncc
python -m baselines.check --methods selective igevpp dlnr mcstereo
python -m baselines.check --methods selective igevpp dlnr mcstereo --max-disp 512 --iters 32
```

`--bidirectional --max-disp D` 输出左图坐标系的单张有符号视差图，`d = x_left - x_right`。下表列出本仓库的推理适配，权重和子模块保持上游版本。

| 方法与命令名 | 双向处理 |
| --- | --- |
| BM `bm`、SGBM `sgbm` | 从 −D 开始搜索 2D 个视差，按 1/16 像素换算 |
| [Census](classical.py) `census` | 5×5 邻域的 24 位描述子，按窗口累积汉明距离 |
| [ZNCC](classical.py) `zncc` | 以零均值归一化互相关最大值选取整数视差 |
| [RAFT-Stereo](models.py) `raft` | 将左图坐标平移 D，输出裁回原图并返回 `-flow_x - D` |
| [IGEV-Stereo、MoCha-Stereo、Selective-IGEV](signed.py) `igev`、`mocha`、`selective` | 在 1/4 尺度构建有符号代价体，调整回归和查表原点 |
| [IGEV++](igev_plus.py) `igevpp` | 三个范围的上界分别为 min(D,192)、min(D,384)、D，各自对齐零视差。小代价体在聚合时补齐，计算概率前裁回 |
| [DLNR](dlnr.py) `dlnr` | 分别推理原始图对与水平翻转图对，恢复方向和坐标后，以 5×5 窗口的 RGB 重投影绝对误差逐像素选择。两次前向均计时 |
| [MC-Stereo](mc_stereo.py) `mcstereo` | 双向相关体保留多峰索引，送入运动编码器时将索引缩放到预训练范围，上采样前扣除零视差偏移 |

Census 和 ZNCC 逐视差计算，窗口超出任一图像、无纹理或最优值并列时该候选或输出无效。深度模型的更新可超出初始范围。DLNR 优先选取投影有效且在范围内的候选，代价相同或二者均无效时保留绝对视差较小的网络输出。各方法的坐标细节见[复现协议](../REPRODUCIBILITY.md#signed-disparity)。

[示例清单](../configs/baselines.example.jsonl) 使用 IGEV 子模块中的 Motorcycle、PlaytableP 两组图。下面的命令限制推理宽度和迭代数，适合 CPU 快速验证。这组清单用于检查预测和耗时。

```powershell
python -m baselines.run --manifest configs/baselines.example.jsonl --methods bm sgbm census zncc raft igev mocha selective igevpp dlnr mcstereo --max-width 224 --num-disp 64 --iters 6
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
python -m baselines.run --methods census zncc --left $L --right $R --max-width 224 --num-disp 64
python -m baselines.run --methods selective --left $L --right $R --max-width 224 --iters 6
python -m baselines.run --methods igevpp --left $L --right $R --max-width 224 --iters 6
python -m baselines.run --methods dlnr --left $L --right $R --max-width 224 --iters 6
python -m baselines.run --methods mcstereo --left $L --right $R --max-width 224 --iters 6
```

只安装 OpenCV 时可用自己的左右图，或先执行 `git submodule update --init -- third_party/IGEV` 获取上面的示例图片。

## 3. 按数据集运行推理和评测

[统一脚本](benchmark.py) 按清单顺序在原始分辨率上推理，每个模型预热一次，默认执行 32 次迭代。可用 `--methods` 覆盖下表的模型组合。默认加载公开 Scene Flow 权重，结果对应本次推理。使用目标数据集上微调过的模型时，加 `--weights-dir checkpoints/baselines/seed0 --custom-weights`，按第 5 节文件名存放。

| 参数 | 默认组合 | 视差设置与计分 |
| --- | --- | --- |
| `sceneflow` | `dlnr mcstereo selective mocha igevpp` | 单向 D = 192，EPE 和 Bad1/2/3 |
| `speck3d` | `mocha selective dlnr igevpp` | 双向 D = 512，默认投影标签 `right-left`，同时统计 B-EPE |
| `kitti2012` | `mocha mcstereo igevpp selective` | 单向 D = 192，noc / all 的 Bad3.0 和 AvgErr |
| `kitti2015` | `mocha mcstereo igevpp selective` | 单向 D = 192，noc / all 的 D1-fg 和 D1-all |

```powershell
python -m baselines.benchmark --dataset sceneflow --manifest data/sceneflow/test.jsonl --output out/compare-sf
python -m baselines.benchmark --dataset speck3d --manifest data/splits/val.jsonl --include-zero --output out/compare-speck
python -m baselines.benchmark --dataset kitti2012 --manifest data/k12/val.jsonl --paper-counts --output out/compare-k12
python -m baselines.benchmark --dataset kitti2015 --manifest data/k15/val.jsonl --paper-counts --output out/compare-k15
```

- Scene Flow 和 SPECK3D 每行需 `left`、`right` 和 `disparity`，可加 `scene_id`、`mask` 和 `split`。只在有效零值可通过掩码等方式区分时使用 `--include-zero`。若 SPECK3D 已保存为左减右，显式指定 `--gt-convention left-right`。
- [KITTI 清单说明](../results/r7/KITTI.md) 中使用 `left` 和 `right` 代替 `prediction`，另保留 `id`、`split`、`gt_noc`、`gt_all` 和 2015 的 `foreground`。`--paper-counts` 检查 2012 年的 39 对或 2015 年的 40 对，具体 ID 由清单决定。评测器要求真值有效处预测均为有限值。
- 读取 `scores/summary.csv` 查看正式计分。`predictions/` 保存推理结果。`predictions/<方法>/run.json` 记录仓库版本、方法、所用子模块版本、权重及清单哈希。与三目结果联合计分时，将各方法目录传给 [scripts.evaluate](../scripts/evaluate.py)，示例见[复现指南](../REPRODUCIBILITY.md#training-and-evaluation)。

### 使用自定义输入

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
- 所有视差采用左图坐标，单位为像素，`d = x_left - x_right`。脚本对 RAFT 和 DLNR 的水平光流取负，对 BM 和 SGBM 的原始输出除以 16。`disparity` 需要同尺寸、单通道的像素视差真值，支持 PFM、NPY、PNG。米制深度需要先根据标定转换为视差。
- 对于 R7 中投影参考 `x_right - x_left`，使用 `--gt-convention right-left`，仅在读取时转换一次。SPECK3D 深度网络双向范围设为 `--bidirectional --max-disp 512`。BM 和 SGBM 要求宽度大于两倍搜索上界加窗口宽度，640 像素示例可用 `--max-disp 192` 单独运行。
- 整批真值统一除以 `--gt-scale`，默认 1。若 PNG 存的是像素视差乘 256，使用 `--gt-scale 256`。默认过滤非有限值和零值，保留负值。`--include-zero` 可保留零值。若提供 `mask`，仅统计其中有限且大于 0 的位置。
- 传统算法默认 `--min-disp 0 --num-disp 128 --block-size 9`。搜索宽度需为 16 的倍数，窗口边长为 5 到 255 的奇数。未启用 `--bidirectional` 时，IGEV 系列、MoCha 和 MC-Stereo 的代价体从零视差开始，范围由 `--max-disp 192` 指定，取 32 的正整数倍。请先确认数据的视差方向适用于这些预训练模型。
- 默认按原图尺寸推理。`--max-width` 可等比缩小大图，搜索范围按缩小后的像素设置。输出用最近邻恢复原图尺寸，并按原宽度与推理宽度之比换算视差。真值始终保持原始分辨率。正式横向比较时请统一推理分辨率并记录参数。

## 4. 查看结果

`baselines.run` 默认每次运行创建 `out/baselines/<时间戳>/`。如果通过 `--output` 指定路径，请使用新目录，避免覆盖上次结果。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次运行的参数 |
| `summary.csv` | 每个方法一行，包含帧数、真值帧数、平均耗时和精度 |
| `<方法>/frames.jsonl` | 逐帧记录输入路径、输出文件名、耗时和误差 |
| `<方法>/000000.npy` | 原图分辨率的 float32 视差，传统方法无效位置为 NaN |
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
| `selective` | `selective-igev.pth` | [Selective-IGEV](https://drive.google.com/file/d/1N0VfCFcAwSEPeXdWcrSS0JlNa4xm2gIn/view) |
| `igevpp` | `igev-plusplus.pth` | [IGEV++](https://drive.google.com/file/d/1n8tu7eoByY_Xpyox5XJnjJC_bGBM2r4M/view) |
| `dlnr` | `dlnr.pth` | [DLNR](https://github.com/David-Zhao-1997/High-frequency-Stereo-Matching-Network/releases/download/v1.0.0/DLNR_SceneFlow.pth) |
| `mcstereo` | `mc-stereo.pth` | [MC-Stereo](https://drive.google.com/file/d/1jfPeAOvjmyMNNftl1cANQICtvLaYprli/view) |

```powershell
python -m baselines.weights --methods igev
python -m baselines.weights --check-only --methods selective igevpp dlnr mcstereo
python -m unittest discover -s tests -p "test_baselines.py" -v
```

省略 `--methods` 时下载或校验全部七份权重。自训练权重可按同样文件名另存一处，在推理命令追加 `--weights-dir path/to/my_weights --custom-weights`。该选项跳过官方文件的哈希匹配，仍严格检查模型参数名和形状。
