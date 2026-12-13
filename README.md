# MR Glasses · 第一人称手势识别

从眼镜摄像头的单通道灰度画面中跟踪手部，判断拇指和食指是否捏合。仓库包含 **3 个 ONNX 模型（合计 3.40 MB）**、推理代码和 Windows 隔空鼠标示例。模型在本地 CPU 上运行。

[快速运行](#快速运行) · [下载模型](#模型接口) · [网络结构](#网络结构) · [评测结果](#评测结果)

| 松开 | 捏合 |
| :---: | :---: |
| <img src="docs/images/open.png" alt="拇指和食指靠近但未接触" width="330"> | <img src="docs/images/pinch.png" alt="拇指和食指接触，骨架标出指尖位置" width="330"> |
| 指尖距离为手掌尺度的 0.38 倍，几何得分 −0.91 | 指尖距离为手掌尺度的 0.04 倍，几何得分 2.72 |

左图中两个指尖已经很近，手指的姿态仍然表明它们处于松开状态。为了区分“靠近”和“接触”，系统既可以从 21 个关键点分析手形，也可以让 V5 直接从手部图像判断接触。

![从灰度摄像头到 YOLO 手部跟踪，再到 V5 和 21 点两条识别路径](docs/images/overview.png)

## 快速运行

### Windows 免安装版（x64）

**[下载一键启动版 ZIP](https://github.com/zhD1dqz/MR-Glasses/releases/latest/download/MR-Glasses-Windows-x64.zip)**

右键选择 **全部解压**，进入解压后的文件夹，双击 **一键启动.cmd**。点击 **打开摄像头** 或 **打开视频**，即可预览识别效果。免安装版自带 Python、运行库和三个模型，无需联网。请保留 `runtime`、`models` 和 `preview` 文件夹。

### 从源码运行

GitHub 的 **Code → Download ZIP** 只包含源码和模型。配置好依赖后，也可以直接双击 **一键启动.cmd** 启动。

以下命令适用于 Windows PowerShell。建议使用带 Tkinter 的 64 位 Python 3.13。模型已随仓库提供，安装依赖后可以离线运行。

```powershell
git clone https://github.com/zhD1dqz/MR-Glasses.git
cd MR-Glasses
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe preview/check_models.py
```

自检会用仓库中的灰度样图运行三个网络，检查输出维度和数值，不需要摄像头。看到 `All three ONNX models passed.` 后，可启动交互演示。

```powershell
.\.venv\Scripts\python.exe preview/airmouse.py
```

1. 点击 **打开视频** 预览本地录像，或点击 **打开摄像头** 使用实时画面。画面倒置时勾选 **旋转 180°**。
2. 将手伸入灰框。出现骨架后，点击 **启用桌面鼠标**，张开手指开始控制。视频回放只做预览。
3. 移动食指控制光标，短捏后松开完成单击。持续捏住并移动手腕可以拖拽，松开即可放下。
4. 按 **Ctrl + Alt + F9** 暂停，窗口获得焦点时也可以按 **Esc**。

## 模型接口

三个模型都接收按 NCHW 排列、归一化到 `[0, 1]` 的单通道 `float32` 图像。请将 [models](models/) 下的三个 JSON 文件与模型一起保留。

| 模型 | 输入 | 输出 | 配套配置 |
| --- | --- | --- | --- |
| [hand-yolo.onnx](models/hand-yolo.onnx) | `images` · 整帧等比缩放并填充至 192 × 192，重试可用 256 × 256 | `boxes_with_quality` · 中心坐标、宽高、手部置信度和框质量 | [检测阈值](models/hand-yolo.json) |
| [student.onnx](models/student.onnx) | `gray` · 旋转对齐的 192 × 192 手部图 | `xy` · 21 对二维坐标，位于裁剪图坐标系 | [几何分类器](models/pinch.json) |
| [pinch-v5-image.onnx](models/pinch-v5-image.onnx) | `hand` · 手框向四周各扩展 10%，等比缩放并补黑至 192 × 192 | `image_scores` · 第 0 列为松开，第 1 列为捏合 | [分类阈值](models/pinch-v5-image.json) |

## 网络结构

### YOLO 手部检测与跟踪

192 × 192 的输入在三个尺度上产生 756 个候选框。检测头预测手框和置信度 `c`，质量头预测框质量 `Q`。在同一置信度分组内，系统按 `c × (0.5 + 0.5Q)` 排序，再通过[跨帧跟踪](preview/dual_hand_tracker.py)确定操作手。

![YOLO26n 的三尺度特征、检测头、框质量头和候选框排序](docs/images/detector.png)

### 21 点定位与几何判定

残差编码器提取多尺度特征，解码器生成 21 张 48 × 48 热图。模型在每张热图峰值附近计算加权中心，得到关节坐标。下面展示同一帧中拇指和食指的定位过程。

| 灰度输入 | 拇指尖 · 点 4 | 食指尖 · 点 8 | 21 点骨架 |
| :---: | :---: | :---: | :---: |
| ![手部图像](docs/images/crop.png) | ![拇指热图](docs/images/thumb.png) | ![食指热图](docs/images/index.png) | ![骨架叠加](docs/images/pose.png) |

在 **仅 21 点** 模式下，[几何分类器](preview/geometry.py)从关节坐标计算 55 个特征，用 90 棵提升树评分。指尖距离不超过手掌尺度的 60%，且得分达到 0.81 时，该帧判为捏合。手掌尺度取掌宽和腕部到中指根部距离中的较大值。

![残差编码器、热图解码、坐标回归与几何分类器](docs/images/landmarks.png)

### V5 图像分类与自适应融合

V5 使用半宽 MobileNetV4 Conv-Small，拼接 48 维局部特征和 128 维全手特征，输出捏合概率。进入捏合的概率阈值约为 0.5686，保持捏合的阈值约为 0.2929。

![V5 的局部与全局特征分支、分类头和双阈值](docs/images/classifier.png)

默认的[自适应融合](preview/vision.py)先用关键点估计指尖距离，仅在指尖接近或捏合持续时调用 V5。通过距离检查后，连续两帧达到进入阈值才触发捏合。选择 **每帧融合** 后，每个有效手帧都会运行 V5。预览画面中手框的英文标签显示单帧几何判断，窗口下方的中文状态显示当前模式经过时序确认的结果。

## 评测结果

### 单帧识别

同一组 3,934 张对齐灰度手部图中有 1,371 张捏合、2,563 张松开。**21 点方法识别出 1,036 张捏合，召回率最高。** 加入指尖距离检查后，V5 将松开误判为捏合的次数从 185 次降至 168 次，少检出 3 张捏合。

| 方法 | 准确率 | 捏合召回率 | 松开误报率 |
| --- | ---: | ---: | ---: |
| 21 点几何判定 | **86.20%** | **75.57%** | 8.12% |
| V5 图像分类 | 82.26% | 62.58% | 7.22% |
| 指尖距离检查 + V5 | 82.61% | 62.36% | **6.55%** |

这些[单帧统计](docs/evaluation/crops.json)从已裁剪的手部图像开始，未计入整帧检测漏检或视频时序确认，因此不能直接用作整套系统的识别率。

### 视频回放

在一段 3,918 帧的[测试录像回放](docs/evaluation/video.json)中，两种融合模式均跟踪到 3,477 个有效手帧。自适应模式将 V5 调用次数从 3,477 次降至 2,108 次，**减少 39.4%**。两种模式逐帧输出的跟踪状态和捏合状态均一致。该结果只覆盖这段录像，调用次数的降幅不等于整体延迟或功耗的降幅。

仓库提供部署权重、推理代码和评测汇总。训练数据、原始录像和训练检查点未随仓库发布。可用自己的视频检查前 150 帧的跟踪情况。

```powershell
.\.venv\Scripts\python.exe preview/airmouse.py --verify-video ".\sample.mp4"
```
