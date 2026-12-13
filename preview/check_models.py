"""Run the three deployment models on CPU without opening a camera or UI."""
from pathlib import Path

import cv2
import numpy as np

from geometry import score
from vision import Fusion


def main():
    root = Path(__file__).resolve().parents[1]
    engine = Fusion(root / "models")
    path = root / "docs/images/crop.png"
    gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    crop = cv2.resize(gray, (192, 192), interpolation=cv2.INTER_AREA)
    for size in (192, 256):
        boxes, _, _ = engine.pose.locator.raw(gray, size)
        if boxes.shape != (21 * (size // 32) ** 2, 6) or not np.isfinite(boxes).all():
            raise ValueError(f"Unexpected detector output at {size}: {boxes.shape}")
        print(f"YOLO {size}: {len(boxes)} candidates")

    xy, peaks = engine.pose.student.run(["xy", "peaks"], {"gray": crop[None, None].astype(np.float32) / 255})
    if xy.shape != (1, 21, 2) or peaks.shape != (1, 21) or not np.isfinite(xy).all() or not np.isfinite(peaks).all():
        raise ValueError("Invalid landmarks or confidence values")
    value = score(xy, engine.pose.rule)[0]
    if not np.isfinite(value):
        raise ValueError("Invalid geometry score")
    print("Student: 21 landmarks and geometric classifier OK")

    height, width = gray.shape
    probability = engine.v5.score(gray, (0, 0, width, height))
    if not 0 <= probability <= 1:
        raise ValueError("Invalid pinch probability")
    print(f"V5: pinch probability = {probability:.4f}")
    print("All three ONNX models passed.")


if __name__ == "__main__":
    main()
