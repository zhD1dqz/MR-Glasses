from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from detection import DeployedPinch, draw_global
from dual_hand_tracker import DualHandTracker
from frame_ops import PinchState
from landmarks import scale
from pose_preview import Recognition, cpu_session, render


ADAPTIVE = "自适应融合"
GLOBAL = "全局识别"
GEOMETRY = "仅 21 点"


@dataclass
class Observation:
    canvas: np.ndarray
    identity: object = None
    near: bool = False
    pinched: bool = False
    v5_called: bool = False
    score: float | None = None
    distance: float | None = None
    counts: tuple = (0, 0)
    elapsed: float = 0.


class Fusion:
    def __init__(self, folder):
        self.pose = Recognition(folder)
        self.v5 = DeployedPinch(folder, lambda path: cpu_session(path.read_bytes()))
        self.reset(False)

    def reset(self, mirror, prefer="right"):
        self.mode = None
        side = ("left" if prefer == "right" else "right") if mirror else prefer
        self.pose.tracker = DualHandTracker(self.pose.locator, side)
        self.pose.poses.clear()
        self.pose.primary = None
        self.pose.locator.reverse = False
        self.reset_gesture()

    def reset_gesture(self):
        self.contacts = PinchState(self.v5)
        self.identity = None
        self.valid = self.calls = 0
        self.following = False

    def process(self, gray, mirror, mode):
        if mode not in (ADAPTIVE, GLOBAL, GEOMETRY):
            raise ValueError(f"Unknown recognition mode: {mode}")
        if self.mode is not None and self.mode != mode:
            self.pose.poses.clear()
            self.reset_gesture()
        self.mode = mode
        start = perf_counter()
        if mode == GLOBAL:
            result = self._global(gray, mirror)
        else:
            result = self._landmarks(gray, mirror, mode)
        result.counts = self.calls, self.valid
        result.elapsed = (perf_counter() - start) * 1000
        return result

    def _global(self, gray, mirror):
        # Use the same association and display box as the landmark path.
        hand, _, _ = self.pose.track(gray)
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if mirror:
            cv2.flip(canvas, 1, dst=canvas)
        if hand is None:
            self.contacts.update(None)
            return Observation(canvas)
        crop = hand.crop_box if hand.crop_box is not None else hand.box
        probability = self.v5.score(gray, crop)
        identity = self.pose.primary
        pinched = self.contacts.update(probability, identity=identity) == "PINCH"
        draw_global(canvas, hand.box, pinched, probability, mirror)
        self.calls += 1
        self.valid += 1
        return Observation(canvas, identity=identity, pinched=pinched,
                           v5_called=True, score=probability)

    def _landmarks(self, gray, mirror, mode):
        hands = self.pose.process(gray, primary_only=True)
        if not hands or hands[0][2] is None:
            self.contacts.update(None)
            self.identity = None
            self.following = False
            return Observation(render(gray, hands, mirror))
        name, box, points, geometry = hands[0]
        identity = self.pose.primary
        if identity is not self.identity:
            self.contacts.update(None)
            self.following = False
            self.identity = identity
        self.valid += 1
        distance = float(np.linalg.norm(points[4] - points[8]) / scale(points))
        # Separate approach and departure gates avoid toggling inference at one boundary.
        near = distance < (.71 if self.following else .60)
        self.following = near
        run_v5 = mode == ADAPTIVE and (near or self.contacts.active)
        probability = None
        if run_v5:
            probability = self.v5.score(gray, self.pose.poses[identity].box)
            self.calls += 1
        # Geometry supplies the gate. Allow a wider gate while contact is held.
        if mode == GEOMETRY:
            probability_for_state = 1. if geometry else 0.
        elif probability is None or distance > (.76 if self.contacts.active else .63):
            probability_for_state = 0.
        else:
            probability_for_state = probability
        pinched = self.contacts.update(probability_for_state, identity=identity) == "PINCH"
        canvas = render(gray, [(name, box, points, pinched)], mirror)
        return Observation(canvas, identity=identity, near=near, pinched=pinched,
                           v5_called=run_v5, score=probability, distance=distance)
