# Training and export source

This directory preserves the course project's model definitions, preprocessing, training and export logic. The inference release in [../models](../models/) is ready for testing with the [root instructions](../README.md). Full retraining requires the private capture groups, annotation tables, pseudo-label shards and prior checkpoints. These inputs are excluded. The training scripts have not been run from scratch in this checkout.

## Training environment

Training used an RTX 4060 Laptop GPU. The scripts use PyTorch, torchvision, timm, Ultralytics, NumPy, OpenCV, scikit-learn, safetensors, protobuf, ONNX, ONNX Runtime and MediaPipe Tasks. The original image and detection environments used timm 1.0.22 and Ultralytics 8.4.229. The root requirements file is for inference only. Keep the labeling and GPU training environments separate from the CPU demo.

## Data and model stages

1. [prepare_latest.py](image/prepare_latest.py) reads the original image/CSV layout under `training/数据/`. Its default output is `image/retrain-20261207/`. It groups recordings before producing detector frames, hand crops and a split summary. Validation groups are 04, 10, 55 and 57. Test groups are 12, 14, 45 and 59.
2. [Detector training](image/hand-yolo/train.py) adapts YOLO26n for one channel and one class. The reported run fine-tuned previous grayscale weights for 4 epochs at batch size 128. The base [export](image/hand-yolo/export.py) and [packing](image/hand-yolo/pack_compact.py) steps precede [quality training](image/hand-yolo/train_quality.py). This last stage reads `yolo/weights/best.pt`, detection manifests and the `deploy-4mb` base bundle under the run directory. It freezes the detector and trains three quality heads for 5 epochs.
3. [model.py](image/model.py) defines the image classifier. The reported [training run](image/train.py) used the `mobilenetv4_conv_small_050` backbone, a previous classifier checkpoint, 4 epochs and batch size 128. Select this backbone explicitly because the generic script also supports an earlier MobileNetV3 model.
4. [label_full.py](landmarks/label_full.py) filters teacher landmarks using original annotations and the group summary. Label generation requires a MediaPipe Hand Landmarker model at `landmarks/hand_landmarker.task`. [student_net.py](landmarks/student_net.py) defines the heatmap network. [train_full.py](landmarks/train_full.py) starts from the earlier grayscale checkpoint. [prepare_192.py](landmarks/prepare_192.py) recrops the accepted examples. [train_192.py](landmarks/train_192.py) fine-tunes the 128-pixel checkpoint in `student-full/` for 8 epochs at batch size 64. Export checks use the original crop shards.
5. [fit_geometry.py](landmarks/fit_geometry.py) implements the candidate rules and validation search. [fit_upright.py](landmarks/fit_upright.py) uses aligned student predictions. The final exported [tree configuration](../models/pinch.json) contains 90 trees and both thresholds. The landmark training scripts expect the selected configuration under `landmarks/web/models/pinch.json`.

Training defaults also cover earlier experiments. See [the experiment summary](../docs/experiments.json) for the actual split counts, model settings and metrics. The CPU release omits the browser and mouse applications. It exposes the same landmark heatmap peak output as the desktop tracker, using [expose_peaks.py](expose_peaks.py) on a coordinate-only export.

