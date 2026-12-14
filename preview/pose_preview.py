from dataclasses import dataclass
from functools import cached_property
import json
import cv2
import numpy as np
import onnxruntime as ort
from onnx_ml_pb2 import ModelProto, TensorProto, AttributeProto
from landmarks import draw, scale, upright_affine
from dual_hand_tracker import DualHandTracker, Detection, center
from detection import DeployedYolo
from geometry import score

SIZE = 192
ACQUIRE_SPAN = 1.25

def open_student(folder):
    # Expose the same peak confidences that the desktop acquisition step compares.
    model = ModelProto.FromString((folder / "student.onnx").read_bytes())
    softmax, = (node for node in model.graph.node if node.op_type == "Softmax")
    node = model.graph.node.add(op_type="ReduceMax", input=[softmax.output[0]], output=["peaks"])
    node.attribute.add(name="axes", type=AttributeProto.INTS, ints=[2])
    node.attribute.add(name="keepdims", type=AttributeProto.INT, i=0)
    tensor = model.graph.output.add(name="peaks").type.tensor_type
    tensor.elem_type = TensorProto.FLOAT
    for dim in (1, 21):
        tensor.shape.dim.add(dim_value=dim)
    return cpu_session(model.SerializeToString(), threads=2)

def cpu_session(model_bytes, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(model_bytes, opts, providers=["CPUExecutionProvider"])


class OrientedYolo(DeployedYolo):
    """Check the opposite view on acquisition and weak full-frame detections."""
    def __init__(self, folder):
        super().__init__(folder, lambda path: cpu_session(path.read_bytes()))
        self.reverse = False
        self.check_orientation = True

    def view(self, gray, reverse, options):
        if not reverse:
            return super().proposals(gray, **options)
        h, w = gray.shape
        def original(box):
            return np.array([w - box[2], h - box[3], w - box[0], h - box[1]])
        return [Detection(original(d.box), d.score, d.source, d.quality,
                          None if d.crop_box is None else original(d.crop_box))
                for d in super().proposals(cv2.rotate(gray, cv2.ROTATE_180), **options)]

    def rank(self, boxes):
        return max((d.score * (.5 + .5 * d.quality) for d in boxes
                    if d.score >= self.threshold), default=0.)

    def proposals(self, gray, *, minimum, size=None, source="FULL"):
        options = dict(minimum=minimum, size=size, source=source)
        current = self.view(gray, self.reverse, options)
        if source != "FULL":
            return current
        quality = self.rank(current)
        if self.check_orientation or quality == 0:
            alternate = self.view(gray, not self.reverse, options)
            if self.rank(alternate) > quality + .08:
                self.reverse = not self.reverse
                return alternate
        return current


@dataclass
class Pose:
    points: np.ndarray
    box: np.ndarray
    frame: int


class Recognition:
    def __init__(self, folder, side="right"):
        self.locator = OrientedYolo(folder)
        self.tracker = DualHandTracker(self.locator, side)
        self.folder = folder
        self.poses = {}
        self.primary = None

    @cached_property
    def student(self):
        return open_student(self.folder)

    @cached_property
    def rule(self):
        return json.loads((self.folder / "pinch.json").read_text("utf8"))

    def infer_crop(self, gray, matrix, box):
        crop = cv2.warpAffine(gray, matrix, (SIZE, SIZE))
        xy, peaks = self.student.run(["xy", "peaks"], {"gray": crop[None, None].astype(np.float32) / 255})
        points = cv2.transform(xy, cv2.invertAffineTransform(matrix))[0]
        if not np.isfinite(points).all() or not np.isfinite(peaks).all():
            return None, 0.
        span = max(box[2:] - box[:2])
        # Reject a peak cluster collapsed onto one spot or a palm on a neighbour.
        palm = points[[0, 5, 9, 13, 17]].mean(0)
        if (not .12 * span < scale(points) < 1.2 * span
                or np.any(palm < box[:2] - .1 * span) or np.any(palm > box[2:] + .1 * span)):
            return None, 0.
        confidence = float(np.median(peaks))
        return points, confidence

    def acquire(self, gray, box, span=ACQUIRE_SPAN):
        middle = center(box)
        factor = SIZE / (span * max(box[2:] - box[:2]))
        best, strength, selected = None, 0., None
        for angle in range(0, 360, 45):
            matrix = cv2.getRotationMatrix2D(tuple(middle), angle, factor)
            matrix[:, 2] += SIZE / 2 - middle
            points, confidence = self.infer_crop(gray, matrix, box)
            if confidence > strength:
                best, strength, selected = points, confidence, matrix
        if best is not None:
            alignment = upright_affine(best, SIZE)
            refined, confidence = self.infer_crop(gray, alignment, box)
            if refined is not None and confidence >= .75 * strength:
                return refined, confidence, alignment
        return best, strength, selected

    def locate_in_box(self, gray, box):
        result = self.acquire(gray, box)
        if result[1] < .04:
            return self.acquire(gray, box, span=1.45)
        return result

    def track(self, gray):
        self.locator.check_orientation = not any(t and t.missed < 2 for t in self.tracker.tracks)
        main, other = self.tracker.step(gray)
        frame = self.tracker.frame
        self.poses = {t: p for t, p in self.poses.items()
                      if t in self.tracker.tracks and frame - p.frame <= 3}
        if self.tracker.ambiguous:
            self.poses.clear()
            return None, None, None
        primary = self.tracker.operation_track
        secondary = next((t for t in self.tracker.tracks if t is not primary), None)
        if other is not None and secondary is self.primary:
            main, other = other, main
            primary, secondary = secondary, primary
        if main is not None:
            self.primary = primary
        return main, other, secondary

    def process(self, gray, *, primary_only=False):
        main, other, secondary = self.track(gray)
        frame = self.tracker.frame
        primary = self.primary
        hands = []
        for detection, track, name in ((main, primary, "MAIN"), (other, secondary, "OTHER")):
            if detection is None or track is None or (primary_only and name != "MAIN"):
                continue
            box = detection.crop_box if detection.crop_box is not None else detection.box
            prior = self.poses.get(track)
            predicted = None
            points, strength = None, 0.
            if prior is not None:
                ratio = max(box[2:] - box[:2]) / max(prior.box[2:] - prior.box[:2])
                predicted = (prior.points - center(prior.box)) * ratio + center(box)
                points, strength = self.infer_crop(gray, upright_affine(predicted, SIZE), box)
            if points is None or strength < .07:
                points, strength, _ = self.locate_in_box(gray, box)
                predicted = None
            if points is not None and strength >= .04:
                if predicted is not None:
                    motion = np.linalg.norm(points - predicted, axis=1) / scale(points)
                    alpha = np.clip(.42 + 2 * motion, .42, 1.)[:, None]
                    points = predicted + alpha * (points - predicted)
                self.poses[track] = Pose(points, box.copy(), frame)
                pinch = bool(score(points, self.rule)[0] >= self.rule["threshold"])
            else:
                self.poses.pop(track, None)
                points, pinch = None, None
            hands.append((name, detection.box, points, pinch))
        return hands


def render(gray, hands, mirror):
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mirror:
        canvas = cv2.flip(canvas, 1)
    for name, box, points, pinch in hands:
        l, t, r, b = box
        if mirror:
            l, r = gray.shape[1] - r, gray.shape[1] - l
        color = (50, 190, 255) if pinch else (110, 220, 130)
        cv2.rectangle(canvas, (l, t), (r-1, b-1), color, 2)
        label = "LOCATING" if points is None else "PINCH" if pinch else "OPEN"
        cv2.putText(canvas, f"{name} {label}", (l, max(20, t-5)), 0, .62, color, 2)
        if points is not None:
            if mirror:
                points = points.copy()
                points[:, 0] = gray.shape[1] - 1 - points[:, 0]
            draw(canvas, points)
    return canvas
