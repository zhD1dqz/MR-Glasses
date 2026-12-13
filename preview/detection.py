from dataclasses import dataclass
import json
import cv2
import numpy as np
from dual_hand_tracker import Detection, separate
from frame_ops import crop_hand, hand_crop_bounds, letterbox, clip_box, overlap

class DeployedYolo:
    label = "YOLO"

    def __init__(self, bundle, load):
        self.config = json.loads((bundle / "hand-yolo.json").read_text(encoding="utf-8"))
        self.threshold = self.config["threshold"]
        self.model = load(bundle / "hand-yolo.onnx")
        self.retry_contrast = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(6, 4))
        self.quality_blend = self.config.get("quality_blend", 0.)

    def ordered(self, boxes):
        scores = boxes[:, 4]
        if self.quality_blend:
            scores = scores * (1 - self.quality_blend + self.quality_blend * boxes[:, 5])
        # Keep the original confidence gates, even when a weak box has higher quality.
        return np.lexsort((-scores, -(boxes[:, 4] >= self.threshold).astype(int)))

    def raw(self, gray, size):
        pixels, (x, y, sx, sy) = letterbox(gray, size)
        image = pixels[None, None].astype(np.float32) / 255
        boxes = self.model.run([self.config["output"]], {self.config["input"]: image})[0][0].T
        return boxes, np.asarray([x, y, x, y]), np.asarray([sx, sy, sx, sy])

    def candidate(self, gray):
        boxes, origin, scale = self.raw(gray, self.config["size"])
        for index in self.ordered(boxes)[:12]:
            cx, cy, bw, bh, score = boxes[index, :5]
            coordinates = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            box = clip_box((coordinates - origin) / scale, gray.shape)
            width, height = box[2:] - box[:2]
            if min(width, height) >= 20 and .4 * height < width < 2.6 * height:
                return box, float(score)
        return None, 0.

    def proposals(self, gray, *, minimum, size=None, source="FULL"):
        raw, origin, scale = self.raw(gray, size or self.config["size"])
        high = raw[raw[:, 4] >= minimum]
        ordered = high[self.ordered(high)]
        centers, radii = ordered[:, :2], ordered[:, 2:4] / 2
        coordinates = (np.column_stack((centers - radii, centers + radii)) - origin) / scale
        h, w = gray.shape
        converted = np.rint(coordinates.clip(0, [w, h, w, h])).astype(int)
        widths, heights = (converted[:, 2:] - converted[:, :2]).T
        valid = (widths >= 20) & (heights >= 20) & (widths > .4 * heights) & (widths < 2.6 * heights)
        proposals = []
        boxes, rows = converted[valid], ordered[valid]
        for box, row in zip(boxes, rows, strict=True):
            if all(separate(box, d.box) for d in proposals):
                quality = float(row[5]) if len(row) > 5 else None
                proposals.append(Detection(box, float(row[4]), source, quality))
                if len(proposals) == 4:
                    break
        if proposals and boxes.shape[0] > 2 and self.quality_blend:
            # Attribute each suppressed proposal to one hand before estimating its edges.
            ious = np.stack([overlap(boxes, p.box) for p in proposals])
            owner = ious.argmax(axis=0)
            for i, hand in enumerate(proposals):
                peers = boxes[(owner == i) & (ious[i] >= .55) &
                              (rows[:, 4] >= max(.19, .55 * hand.score)) &
                              (rows[:, 5] >= hand.quality - .15)]
                if len(peers) < 3:
                    continue
                # Two observations must support each outward extension.
                edges = np.sort(peers, axis=0)
                spread = np.r_[hand.box[:2] - edges[1, :2], edges[-2, 2:] - hand.box[2:]]
                limit = np.tile(hand.box[2:] - hand.box[:2], 2) * .22
                extension = np.rint(spread.clip(0, limit)).astype(int)
                hand.crop_box = hand.box + extension * [-1, -1, 1, 1]
        return proposals

    def retry_proposals(self, gray, *, minimum, source, size=None, enhance=False):
        if enhance:
            sampled = gray[::4, ::4]
            highlights = np.mean(sampled >= 246) >= .025 or np.mean(sampled >= 253) >= .005
            if highlights:
                return self.proposals(self.retry_contrast.apply(gray), minimum=max(minimum, .42),
                                      source="LIGHT-ROI" if source == "ROI" else "LIGHT")
        return self.proposals(gray, minimum=minimum, size=size, source=source)


class DeployedPinch:
    def __init__(self, bundle, load):
        self.config = json.loads((bundle / "pinch-v5-image.json").read_text(encoding="utf-8"))
        self.enter = self.config["threshold"]
        self.release = self.config.get("thresholds", {}).get("fpr10", self.enter)
        self.model = load(bundle / "pinch-v5-image.onnx")

    def score(self, gray, box):
        crop = crop_hand(gray, tuple(box))[None, None].astype(np.float32) / 255
        return float(self.model.run([self.config["output"]], {self.config["input"]: crop})[0][0, 1])


def load_deployment(bundle, *, hands_only=False, locator_bundle=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1

    def load(model):
        return ort.InferenceSession(model.read_bytes(), sess_options=options,
                                    providers=["CPUExecutionProvider"])

    return DeployedYolo(locator_bundle or bundle, load), None if hands_only else DeployedPinch(bundle, load)


@dataclass(frozen=True)
class TrackedFrame:
    primary: Detection | None
    other: Detection | None
    state: str
    pinch_score: float | None
    pinch_state: str


def analyze_tracked_frame(gray, tracker, classifier, *, pinch_state=None):
    primary, other = tracker.step(gray)
    if tracker.ambiguous:
        primary = None
    state = "AMBIGUOUS" if tracker.ambiguous else "NO OP" if primary is None else "TRACKING"
    if classifier is None:
        return TrackedFrame(primary, other, state, None, "")
    if primary is None:
        if pinch_state is not None:
            pinch_state.update(None)
        return TrackedFrame(primary, other, state, None, "WAIT")
    box = primary.crop_box if primary.crop_box is not None else primary.box
    score = classifier.score(gray, box)
    label = (pinch_state.update(score, identity=tracker.operation_track) if pinch_state is not None
             else "PINCH" if score >= classifier.enter else "OPEN")
    return TrackedFrame(primary, other, state, score, label)


def draw_tracks(frame, primary, other, state, uncertain=(), pinch_state="", *, mirror=False):
    if mirror:
        cv2.flip(frame, 1, dst=frame)

    def display_box(box):
        x, y, right, bottom = box
        right, bottom = right - 1, bottom - 1
        if mirror:
            last_column = frame.shape[1] - 1
            x, right = last_column - right, last_column - x
        return x, y, right, bottom

    colors = ((239, 202, 55), (100, 231, 148))
    for detection, color, text in zip((primary, other), colors, ("OP", "OTHER"), strict=True):
        if detection is None:
            continue
        crop = detection.crop_box if detection.crop_box is not None else detection.box
        x, y, right, bottom = display_box(hand_crop_bounds(crop, frame.shape))
        cv2.rectangle(frame, (x, y), (right, bottom), color, 3, cv2.LINE_AA)
        cv2.putText(frame, f"{text} {detection.score:.2f}", (x + 4, max(y - 7, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, .56, color, 2, cv2.LINE_AA)
    for candidate in uncertain:
        x, y, right, bottom = display_box(candidate.box)
        cv2.rectangle(frame, (x, y), (right, bottom), (192, 192, 192), 2, cv2.LINE_AA)
    label = f"GRAY YOLO  |  {state}"
    if pinch_state:
        label += f"  |  V5 {pinch_state}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(label, font, .62, 2)[0][0]
    cv2.rectangle(frame, (10, 10), (30 + width, 41), (27, 27, 27), -1)
    cv2.putText(frame, label, (20, 32), font, .62, colors[0], 2, cv2.LINE_AA)
