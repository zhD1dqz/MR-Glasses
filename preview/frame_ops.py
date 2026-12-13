import cv2
import numpy as np

INPUT_SIZE = SIZE = 192

def clip_box(box, shape):
    height, width = shape
    return np.asarray(box).clip(0, [width, height, width, height]).round().astype(int)


def expand_box(box, shape, margin):
    padding = (box[2:] - box[:2]) * margin
    return clip_box(box + np.concatenate((-padding, padding)), shape)


def overlap(boxes, box):
    intersections = (np.minimum(boxes[:, 2:], box[2:]) -
                     np.maximum(boxes[:, :2], box[:2])).clip(0).prod(axis=1)
    total = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + np.prod(box[2:] - box[:2])
    return intersections / np.maximum(total - intersections, 1)


def follow_box(previous_gray, work, box, shape):
    scale = np.array([work.shape[1] / shape[1], work.shape[0] / shape[0]])
    x1, y1, x2, y2 = clip_box(box * np.tile(scale, 2), work.shape)
    mask = np.zeros_like(work)
    mask[y1:y2, x1:x2] = 255
    points = cv2.goodFeaturesToTrack(previous_gray, 40, .02, 5, mask=mask)
    if points is None:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, work, points, None)
    if moved is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(work, previous_gray, moved, None)
    if back is None:
        return None
    valid = (status.ravel() == 1) & (back_status.ravel() == 1)
    valid &= np.linalg.norm((points - back)[:, 0], axis=1) < 1.5
    if valid.sum() < 5:
        return None
    step = np.median((moved - points)[valid, 0], axis=0) / scale
    return box + np.tile(step, 2)


def small_gray(gray):
    return cv2.resize(gray, (384, max(1, round(gray.shape[0] * 384 / gray.shape[1]))),
                      interpolation=cv2.INTER_AREA)


class PinchState:
    def __init__(self, model):
        self.model = model
        self.identity = None
        self.reset()

    def reset(self):
        self.active = False
        self.pending = 0

    def update(self, score, loop=False, *, identity=None):
        if score is None or identity is not self.identity:
            self.reset()
            self.identity = identity
        if score is None:
            return "NO HAND"
        next_state = loop or score >= (self.model.release if self.active else self.model.enter)
        self.pending = self.pending + 1 if next_state != self.active else 0
        frames = 3 if self.active and score >= .12 else 2
        if self.pending >= frames:
            self.active = next_state
            self.pending = 0
        return "PINCH" if self.active else "OPEN"


def hand_crop_bounds(box, shape):
    """Return the exact half-open source rectangle used by V5."""
    h, w = shape[:2]
    left, top, right, bottom = box
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("Hand box must be nonempty and inside the original frame")
    dx = int((right - left) * 0.1 + 0.5)
    dy = int((bottom - top) * 0.1 + 0.5)
    return max(0, left - dx), max(0, top - dy), min(w, right + dx), min(h, bottom + dy)


def crop_hand(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop and letterbox an original uint8 grayscale or BGR frame."""
    if frame.dtype != np.uint8 or frame.ndim not in (2, 3):
        raise ValueError("Expected a uint8 grayscale or BGR frame")
    if frame.ndim == 3 and frame.shape[2] != 3:
        raise ValueError("Expected three BGR channels")
    left, top, right, bottom = hand_crop_bounds(box, frame.shape)
    region = frame[top:bottom, left:right]
    if region.ndim == 3:
        region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    h, w = region.shape
    scale = INPUT_SIZE / max(h, w)
    rw, rh = max(1, int(scale * w + 0.5)), max(1, int(scale * h + 0.5))
    resized = cv2.resize(region, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    x, y = (INPUT_SIZE - rw) // 2, (INPUT_SIZE - rh) // 2
    canvas[y:y + rh, x:x + rw] = resized
    return canvas


def sample_axis(source, length):
    denominator = 2 * length
    positions = np.clip((2 * np.arange(length, dtype=np.int32) + 1) * source - length,
                        0, denominator * (source - 1))
    first, remainder = np.divmod(positions, denominator)
    return first, np.minimum(first + 1, source - 1), remainder, denominator


def resize_gray(frame, width, height):
    """Use the same pixel-center bilinear arithmetic as the camera frontend."""
    y0, y1, fy, yunit = sample_axis(frame.shape[0], height)
    x0, x1, fx, xunit = sample_axis(frame.shape[1], width)
    top = frame[np.ix_(y0, x0)] * (xunit - fx) + frame[np.ix_(y0, x1)] * fx
    bottom = frame[np.ix_(y1, x0)] * (xunit - fx) + frame[np.ix_(y1, x1)] * fx
    unit = xunit * yunit
    total = top * (yunit - fy[:, None]) + bottom * fy[:, None]
    return ((total + unit // 2) // unit).astype(np.uint8)


def letterbox(frame, size=SIZE):
    h, w = frame.shape
    scale = size / max(h, w)
    rw, rh = max(1, int(w * scale + .5)), max(1, int(h * scale + .5))
    left, top = (size - rw) // 2, (size - rh) // 2
    pixels = np.full((size, size), 114, dtype=np.uint8)
    pixels[top:top + rh, left:left + rw] = resize_gray(frame, rw, rh)
    return pixels, (left, top, rw / w, rh / h)
