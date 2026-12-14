"""Export and check the single-class YOLO detector for the local V5 test page."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from train import HERE, IMAGE_SIZE
from ultralytics import YOLO

sys.path.append(str(HERE.parent))
from export_torch import export_model
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--dynamic", action="store_true", help="Export one detector graph that supports 192 and 256 pixels.")
    parser.add_argument("--validation-list", type=Path)
    args = parser.parse_args()
    size = args.image_size
    if size < 64 or size % 32:
        parser.error("The detector image size must be at least 64 and divisible by 32.")
    model = YOLO(args.checkpoint).model.float().cpu().eval()
    parameters = sum(p.numel() for p in model.parameters())
    channels = model.model[0].conv.in_channels
    model.fuse(verbose=False)
    head = model.model[-1]
    head.export, head.format = True, "onnx"
    head.dynamic = args.dynamic
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "hand-yolo.partial.onnx"
    example = torch.zeros(1, channels, size, size)
    torch.set_num_threads(4)
    with torch.inference_mode():
        axes = {"images": {2: "height", 3: "width"}, "boxes": {2: "anchors"}} if args.dynamic else None
        export_model(model, (example,), temporary, input_names=["images"],
                     output_names=["boxes"], dynamic_axes=axes, opset_version=17)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = ort.InferenceSession(temporary.read_bytes(), sess_options=opt, providers=["CPUExecutionProvider"])
    examples = ([args.validation_list.parent / name for name in
                 args.validation_list.read_text(encoding="utf-8").splitlines() if name]
                if args.validation_list else sorted((HERE / "data" / "images" / "validation").glob("*.jpg")))
    if not examples:
        raise ValueError("No validation images for export comparison")
    differences = []
    for check_size in sorted({size, 192, 256}) if args.dynamic else (size,):
        for index in np.linspace(0, len(examples) - 1, 16, dtype=int):
            bgr = cv2.imdecode(np.fromfile(examples[index], dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            factor = check_size / max(h, w)
            rw, rh = round(w * factor), round(h * factor)
            x, y = (check_size - rw) // 2, (check_size - rh) // 2
            frame = np.full((check_size, check_size, 3), 114, np.uint8)
            frame[y:y+rh, x:x+rw] = cv2.resize(bgr, (rw, rh))
            pixels = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[None] if channels == 1
                      else frame[:, :, ::-1].transpose(2, 0, 1))
            data = np.ascontiguousarray(pixels[None], dtype=np.float32) / 255
            with torch.inference_mode():
                wanted = model(torch.from_numpy(data)).numpy()
            actual = session.run(["boxes"], {"images": data})[0]
            assert actual.shape == (1, 5, sum((check_size // stride) ** 2 for stride in (8, 16, 32)))
            np.testing.assert_allclose(actual, wanted, atol=0.001, rtol=0.0002)
            assert ((actual[:, 4] >= 0) & (actual[:, 4] <= 1)).all()
            differences.append(float(np.max(np.abs(actual - wanted))))
    target = output / "hand-yolo.onnx"
    temporary.replace(target)
    info = {"size": size, "channels": channels, "dynamic": args.dynamic, "input": "images", "output": "boxes",
            "parameters": parameters,
            "onnx_bytes": target.stat().st_size, "parity_frames": len(differences),
            "max_absolute_output_delta": max(differences)}
    (output / "export.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    main()
