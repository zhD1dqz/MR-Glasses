# MR Glasses · First-person pinch recognition

MR Glasses tracks a hand in grayscale video and detects contact between the thumb and index finger. Three ONNX models totaling **3.40 MB** run locally on the CPU. The Windows app previews a camera feed or a recording.

**[Download the portable Windows app (x64)](https://github.com/zhD1dqz/MR-Glasses/releases/latest/download/MR-Glasses-Windows-x64.zip)** · [Quick start](#quick-start) · [Models](#models) · [Architecture](#architecture) · [Evaluation](#evaluation)

## Gesture demos

![Synchronized comparison of the input, landmark tracking and V5 global recognition](docs/demos/comparison.gif)

[Input video](docs/demos/input.mp4) · [21-landmark demo](docs/demos/landmarks.mp4) · [Global Recognition demo](docs/demos/global.mp4)

The animation runs both methods on the same frames from the input video. In **Global Recognition**, a **red box** indicates a pinch and a **cyan box** indicates an open hand. The three MP4 links show the source clip and two earlier screen recordings. Their overlays differ slightly from the current preview.

## Quick start

1. Download the [Windows x64 ZIP](https://github.com/zhD1dqz/MR-Glasses/releases/latest/download/MR-Glasses-Windows-x64.zip), choose **Extract All**, and open the extracted folder. The portable build includes Python, dependencies and model weights.
2. Double-click `一键启动.cmd`. Keep the `runtime`, `models` and `preview` folders together.
3. Select **Play Sample** (播放示例) to try the included clip, **Open Camera** (打开摄像头) or **Open Video** (打开视频). Start with camera index 0. If the view is upside down, check **Rotate 180°** (旋转 180°).
4. Use the top-right menu to switch modes during playback. Press **Esc** or select **Stop** (停止) to stop the preview.

The interface uses Chinese labels. The side selector lets you prefer a hand on the right (画面右侧) or left (画面左侧) of the preview.

| Mode | How it detects a pinch | Preview |
| --- | --- | --- |
| **Adaptive Fusion** · 自适应融合 (default) | Estimates fingertip distance and runs V5 when the tips approach or a pinch is active. | Hand box, skeleton and gesture state |
| **Global Recognition** · 全局识别 | Runs V5 on the tracked hand crop. It skips landmark inference and the fingertip distance check. | Red or cyan box and V5 score, no skeleton |
| **Landmarks Only** · 仅 21 点 | Evaluates hand geometry from 21 points without calling V5. | Hand box, skeleton and gesture state |

### Run from source

GitHub's source archives include the models. For the bundled runtime, use the portable ZIP above. To set up a development environment, use PowerShell and 64-bit Python 3.13 with Tkinter.

```powershell
git clone https://github.com/zhD1dqz/MR-Glasses.git
cd MR-Glasses
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe preview/check_models.py
.\.venv\Scripts\python.exe preview/app.py
```

The model check uses a bundled image and requires no camera. To open directly in Global Recognition, add `--mode global`. The other options are `adaptive` and `landmarks`.

## Models

All three networks accept grayscale `float32` tensors in NCHW order, scaled to `[0, 1]`. Keep the JSON configuration files alongside the weights.

| Model | Input | Output | Configuration |
| --- | --- | --- | --- |
| [hand-yolo.onnx](models/hand-yolo.onnx) | `images` · Full frame, resized and padded to 192 × 192, with a 256 × 256 retry | `boxes_with_quality` · Box center, width, height, hand confidence and box quality | [Detection thresholds](models/hand-yolo.json) |
| [pinch-v5-image.onnx](models/pinch-v5-image.onnx) | `hand` · Hand box expanded by 10% on each side, resized and padded to 192 × 192 | `image_scores` · Open and pinch probabilities, in that order | [Contact thresholds](models/pinch-v5-image.json) |
| [student.onnx](models/student.onnx) | `gray` · Rotation-aligned 192 × 192 hand crop | `xy` · 21 pairs of coordinates in the crop | [Geometry classifier](models/pinch.json) |

## Architecture

```mermaid
flowchart LR
  A[Grayscale frame] --> B[YOLO hand tracking]
  B -->|Global| C[V5 image classifier]
  B -->|Adaptive| D[Landmarks and fingertip gap]
  D -->|Near or holding| C
  D -->|Apart| F[Temporal confirmation]
  B -->|Landmarks only| E[21 points and geometry classifier]
  C --> F
  E --> F
  F --> G[Open or pinch]
```

### Hand detection and tracking

At 192 × 192, YOLO26n generates 756 candidates across three scales. One head predicts the box and hand confidence `c`. The other estimates box quality `Q`. Within each confidence group, the detector ranks candidates by `c × (0.5 + 0.5Q)`. The [tracker](preview/dual_hand_tracker.py) associates boxes across frames to follow the selected hand.

![YOLO26n feature scales, detection head, box quality head and candidate ranking](docs/images/detector.png)

All modes share the same tracker, hand selection and box coordinates. When a detection is weak, an established single-hand track can keep it if both the predicted position and the hand’s appearance agree. The extra 10% margin belongs to the V5 input crop only. Switching modes keeps the track and clears the previous gesture state.

### Global Recognition

V5 combines 48 local features with 128 whole-hand features from a half-width MobileNetV4 Conv-Small backbone. The [temporal filter](preview/frame_ops.py) confirms a pinch after two consecutive scores at or above 0.5686. A lower threshold of about 0.2929 helps maintain the pinch through small changes in the image.

![V5 local and global features, classifier and contact thresholds](docs/images/classifier.png)

### Landmark estimation and geometry

| Open | Pinching |
| :---: | :---: |
| <img src="docs/images/open.png" alt="The thumb and index finger are close but still separated" width="320"> | <img src="docs/images/pinch.png" alt="The thumb and index fingertips touch" width="320"> |
| Fingertip gap 0.38 × palm size · geometry score −0.91 | Fingertip gap 0.04 × palm size · geometry score 2.72 |

The left example shows why fingertip distance alone can be misleading. The fingers look close in the image, yet the shape of the hand still indicates an open gesture. The landmark overlay above illustrates the geometric method. **Global Recognition** keeps the hand visible without dots or skeleton lines.

A residual encoder and decoder produce 21 heatmaps, each 48 × 48 pixels. The model estimates each joint position from the weighted center of a small window around its heatmap peak.

| Grayscale crop | Thumb tip · point 4 | Index tip · point 8 | All 21 landmarks |
| :---: | :---: | :---: | :---: |
| ![Input crop](docs/images/crop.png) | ![Thumb heatmap](docs/images/thumb.png) | ![Index heatmap](docs/images/index.png) | ![Hand skeleton](docs/images/pose.png) |

The [geometry classifier](preview/geometry.py) scores 55 distances and angle-related features with 90 boosted trees. A frame qualifies as a pinch when the gap is at most 60% of palm size and the score reaches 0.81. Palm size is the larger of palm width and the wrist-to-middle-knuckle distance.

![Residual encoder, heatmap decoder, joint coordinates and geometry classifier](docs/images/landmarks.png)

### Adaptive Fusion

[Adaptive Fusion](preview/vision.py) uses the normalized fingertip gap to decide when to run V5. It starts checking the image when the gap falls below 0.60 of palm size and uses a wider threshold as the fingers separate. The preview reports the V5 score when available, the call count and the processing time for the current frame.

## Evaluation

### Single-frame pinch classification

The [crop evaluation](docs/evaluation/crops.json) used 3,934 aligned grayscale hand images, including 1,371 pinches and 2,563 open hands. The landmark method detected 1,036 true pinches. Adding a distance check to V5 reduced false positives from 185 to 168 while missing three additional pinches.

| Method | Accuracy | Pinch recall | False positive rate |
| --- | ---: | ---: | ---: |
| Landmark geometry | **86.20%** | **75.57%** | 8.12% |
| V5 image classification | 82.26% | 62.58% | 7.22% |
| Fingertip distance check + V5 | 82.61% | 62.36% | **6.55%** |

These scores measure classification on prepared hand crops. They exclude detection failures and temporal confirmation.

### Video replay

In the [included sample](docs/demos/input.mp4), both Global Recognition and Landmarks Only drew a box on the same 278 of 288 frames. The coordinates matched on every frame with a box. The two classifiers can still disagree about fingertip contact.

Each mode processed the same [3,918-frame recording](docs/evaluation/video.json). Global Recognition only needs a tracked hand box. The other modes also require usable landmarks, which explains the different valid-frame counts.

| Mode | Valid frames | V5 calls | Frames labeled as pinch |
| --- | ---: | ---: | ---: |
| Adaptive Fusion | 3,477 | 2,108 | 108 |
| Global Recognition | 3,727 | 3,727 | 243 |
| Landmarks Only | 3,477 | 0 | 312 |

The last column counts predicted frames, not distinct gestures or verified contacts. The original recordings, training data and training checkpoints remain outside this repository. To check the first 150 frames of your own recording, run the following command from the source environment.

```powershell
.\.venv\Scripts\python.exe preview/app.py --verify-video ".\sample.mp4" --mode global
```
