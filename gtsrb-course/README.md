# GTSRB 道路交通标志识别

本项目在华为云 ModelArts 的 MindSpore 环境中训练 43 类交通标志分类器。输入为裁好的单个标志图。代码把图像统一缩放到 32×32，默认运行三组实验。

| 实验 | 模型 | 训练预处理 |
| --- | --- | --- |
| `lenet` | LeNet-5 | 缩放、归一化 |
| `resnet18` | 小图输入版 ResNet18 | 与 LeNet 相同 |
| `resnet18_aug` | 同一个 ResNet18 结构 | 基础预处理，加随机亮度和高斯模糊 |

训练集和验证集来自官方训练图像，并按类别和拍摄序列分开。每组按**验证集准确率**保存最好的权重。三组在同一套官方测试集上分别测原图、模拟低光、模拟模糊，输出 Accuracy 和 Macro-F1。低光和模糊是对测试图像的可控模拟。

## 1. 创建华为云训练环境

1. 在华为云打开 **ModelArts → Notebook**，在课程分配的区域和资源池创建实例。选 **1 × ascend-snt9b1**。三组训练会在这一张卡上依次运行。
2. 在预置镜像里找 **MindSpore 2.7.2 + CANN 8.5.2**。中国站官方镜像示例为 `mindspore_2.7.2-cann_8.5.2-py_3.11-hce_2.0.2512-aarch64-snt9b`。若账号未列出这一条，选控制台标明适配当前卡型的其他 MindSpore 预置镜像，使用镜像自带的 MindSpore、CANN 和 NumPy。
3. 启动 **JupyterLab**，上传最新版 `ModelArts_GTSRB.zip`，在它所在目录打开 **Terminal**。若镜像有多个 Python 环境，用已预装 MindSpore 的那个 Python。

```bash
python -m zipfile -e ModelArts_GTSRB.zip gtsrb_course
cd gtsrb_course
npu-smi info
python -c "from PIL import Image; print(Image.Resampling.BILINEAR)"
python -u train.py --device Ascend --quick-check
```

若 Pillow 检查报错，在当前 Python 环境补装 `python -m pip install 'Pillow>=9.1,<12'`。快速试跑用临时模拟图像，依次对 LeNet 和带增强的 ResNet18 各做一批训练，再验证评估和权重读写。首次运行会编译计算图。出现 **`QUICK CHECK PASSED on Ascend`** 后再准备正式数据。

若设备能初始化但提示数据下沉、数据队列或数据传输错误，可用 `python -u train.py --device Ascend --quick-check --no-sink` 再试。若成功，正式训练也带上 `--no-sink`，训练仍使用 Ascend。若报 CANN、驱动或设备初始化错误，先检查实例卡型和预置镜像是否匹配。

[华为云官方镜像列表](https://support.huaweicloud.com/docker-modelarts/docker-modelarts_6030.html) · [创建 Notebook](https://support.huaweicloud.com/devtool-modelarts/devtool-modelarts_3495.html) · [JupyterLab 上传说明](https://support.huaweicloud.com/devtool-modelarts/modelarts_30_0043.html)

## 2. 准备 GTSRB 数据

云上能访问数据源时，在项目目录执行：

```bash
python -u prepare_data.py
```

程序会下载三个官方 ZIP。训练集压缩包约 276 MB，传输过程中每隔约 5 秒报告进度和速度。超时后会重试，按 Ctrl+C 中断后重新运行同一条命令可以从新版脚本保留的 .part 文件继续。原始图像加压缩包共约 1 GB，另需为模型权重留空间。数据准备完成时会列出样本数，官方测试集应为 **12,630 张**。

若云上下载慢或无法访问外网，可先在网络可用的机器从[官方数据下载目录](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/)下载以下三个 ZIP，上传至云端项目的 `data/archives/`。超过 100 MB 的训练集 ZIP 可通过 JupyterLab 上传工具使用 OBS 中转。保留文件名和 ZIP 格式。

- `GTSRB_Final_Training_Images.zip`
- `GTSRB_Final_Test_Images.zip`
- `GTSRB_Final_Test_GT.zip`

```bash
python -u prepare_data.py --offline
```

## 3. 启动训练

快速试跑通过且 GTSRB 数据准备完成后，执行三组对比，每组 12 轮。命令会打印设备和数据量，正式结果使用新目录。

```bash
set -o pipefail
python -u train.py --device Ascend --experiment all --epochs 12 --output runs/final 2>&1 | tee final_training.log
```

`--experiment lenet`、`--experiment resnet18`、`--experiment resnet18_aug` 可分别运行。设备内存不足时用 `--batch-size 32`，正式对比时三组使用同一批大小。Terminal 中断后，可以用新输出目录单独重跑中断的实验。

### 单独检查两种图像增强

已有 `runs/final` 时，可以补跑两组 ResNet18。仅亮度组和仅模糊组各使用原联合增强里对应的概率与参数范围。数据划分、种子、学习率、批大小和轮数沿用正式训练。若正式训练用了不同参数，把下方命令改为对应值。

~~~bash
set -o pipefail
python -u train.py --device Ascend --experiment ablation --epochs 12 \
  --batch-size 256 --workers 8 --learning-rate 0.001 --seed 42 \
  --output runs/ablation 2>&1 | tee ablation_training.log
~~~

消融结果在 `runs/ablation/comparison.csv`。与 `runs/final/comparison.csv` 中无增强和联合增强的两组 ResNet18 合并比较。同一测试条件下，先比较单独亮度和单独模糊各自超过无增强基线多少，再看联合增强相对单独增强是否还有收益。比较原图、低光、模糊的 Accuracy 和 Macro-F1。
## 4. 下载结果

- `runs/final/comparison.csv` 汇总三组模型在三个测试条件下的指标，共 9 行。
- 每组的 `best.ckpt` 是验证集准确率最好的权重。`history.csv` 记录每轮的最后一批训练损失和验证准确率。
- `confusion_clean.csv` 是原图测试混淆矩阵，行是真实类别，列是预测类别，类别编号为 0–42。
- `run_config.json` 记录设备、框架版本、数据量和训练参数。保留 `final_training.log` 和 Notebook 的 Ascend 资源配置截图。

```bash
python -m zipfile -c gtsrb_results.zip runs/final final_training.log
```

在 JupyterLab 下载 `gtsrb_results.zip` 后，回 ModelArts 控制台停止 Notebook 实例。

## 代码来源

- LeNet-5 结构依据课程《物体识别实验手册》配套 CIFAR-10 Notebook。
- ResNet18 依据课程《MindSpore搭建ResNet网络实现图像分类任务》配套的 [MindSpore Models ResNet](https://gitee.com/mindspore/models/tree/r2.1/official/cv/ResNet)，保留两层卷积残差块，将输入层改为适用于 32×32 图像的 3×3 卷积。上游代码使用 Apache 2.0 许可证。
- 数据集由 [German Traffic Sign Benchmarks](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) 提供。按退化条件报告指标的实验设计参考 [Choi 等人，2026](https://doi.org/10.3390/a19070557)。

