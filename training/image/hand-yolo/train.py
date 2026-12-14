"""Train a half-width YOLO26n to detect a single class from hand boxes."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / "settings"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "settings" / "matplotlib"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
sys.path.insert(0, str(HERE / "packages"))

import torch
from ultralytics import YOLO
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT, SETTINGS, YAML

IMAGE_SIZE = 192


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "hand.yaml")
    parser.add_argument("--name", default="half-width")
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--weights", type=Path, help="Initialize a fresh training run with a local checkpoint.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Run prepare.py before training: {args.data}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this training run")
    SETTINGS["sync"] = False
    torch.set_num_threads(4)
    if args.resume:
        YOLO(str(args.resume)).train(resume=True, workers=args.workers, batch=args.batch, device=0)
        return

    if args.weights:
        if not args.weights.is_file():
            parser.error(f"Could not find local weights: {args.weights}")
        model = YOLO(str(args.weights.resolve()), task="detect")
    else:
        architecture = YAML.load(ULTRALYTICS_ROOT / "cfg" / "models" / "26" / "yolo26.yaml")
        depth, width, ceiling = architecture["scales"]["n"]
        architecture.update(nc=1, end2end=False, scales={"n": [depth, width / 2, ceiling]})
        config = HERE / "hand-yolo26n.yaml"
        YAML.save(config, architecture)
        model = YOLO(str(config), task="detect")
    parameters = sum(p.numel() for p in model.model.parameters())
    print(f"YOLO26n half width: {parameters:,} parameters, {IMAGE_SIZE}x{IMAGE_SIZE}, one class", flush=True)
    model.train(data=str(args.data.resolve()), project=str(args.project.resolve()), name=args.name,
                imgsz=IMAGE_SIZE, epochs=args.epochs, batch=args.batch, device=0, workers=args.workers,
                seed=129, pretrained=bool(args.weights), optimizer="AdamW",
                lr0=0.0008 if args.weights else 0.0025, cos_lr=True, warmup_epochs=0.25 if args.weights else 0.75,
                mosaic=0.15 if args.weights else 0.3, close_mosaic=1 if args.weights else 2,
                translate=0.12, scale=0.35, degrees=8, fliplr=0.5,
                hsv_h=0.01, hsv_s=0.35, hsv_v=0.25, plots=False, verbose=False)


if __name__ == "__main__":
    main()
