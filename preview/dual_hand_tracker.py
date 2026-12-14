"""Keep the operating hand and the other hand associated across grayscale frames."""

from dataclasses import dataclass
from itertools import combinations, product

import cv2
import numpy as np

from frame_ops import clip_box, expand_box, follow_box, overlap, small_gray


@dataclass
class Detection:
    box: np.ndarray
    score: float
    source: str = "FULL"
    quality: float | None = None
    crop_box: np.ndarray | None = None

    def translated(self, dx, dy):
        offset = np.array([dx, dy, dx, dy])
        crop = None if self.crop_box is None else self.crop_box + offset
        return Detection(self.box + offset, self.score, self.source, self.quality, crop)


def center(box):
    return (box[:2] + box[2:]) * .5


def extent(box):
    return max(float(np.linalg.norm(box[2:] - box[:2])), 1.)


def patch(gray, box):
    x, y, right, bottom = box
    pixels = cv2.resize(gray[y:bottom, x:right], (12, 12), interpolation=cv2.INTER_AREA)
    levels = pixels.astype(np.float32).ravel()
    levels -= levels.mean()
    return levels / max(float(np.linalg.norm(levels)), 1.)


def separate(a, b):
    return overlap(a[None, :], b)[0] < .55 and np.linalg.norm(center(a) - center(b)) >= .22 * min(extent(a), extent(b))


class Track:
    def __init__(self, detection, gray):
        self.box = detection.box
        self.crop_offset = None if detection.crop_box is None else detection.crop_box - detection.box
        self.score = detection.score
        self.template = patch(gray, self.box)
        self.velocity = np.zeros(2)
        self.missed = 0
        self.hits = 1

    def predicted(self):
        return self.box + np.tile(self.velocity * min(self.missed + 1, 4), 2)

    def update(self, detection, gray, high):
        if detection is None:
            self.missed += 1
            return
        step = (center(detection.box) - center(self.box)) / (self.missed + 1)
        self.velocity = .55 * self.velocity + .45 * step
        self.box = detection.box
        self.crop_offset = None if detection.crop_box is None else detection.crop_box - detection.box
        self.score = detection.score
        self.missed = 0
        self.hits += 1
        if detection.score >= high:
            current = patch(gray, self.box)
            if float(self.template @ current) > .25:
                self.template = .85 * self.template + .15 * current


class DualHandTracker:
    """One whole-frame pass, plus at most one same-model crop or search pass."""

    audit_period = 10
    max_missed = 12
    flow_frames = 3
    single_recovery_window = 8

    def __init__(self, detector, side):
        self.detector = detector
        self.side = side
        self.high = detector.threshold
        self.low = min(self.high, .19)
        self.tracks = [None, None]
        self.frame = 0
        self.calls = 0
        self.ambiguous = False
        self.waiting_pair = False
        self.separated = None
        self.waited = 0
        self.pending_single = None
        self.recovery = ""
        self.candidates = []
        self.previous_gray = None
        self.operation_track = None
        self.try_highlight_retry = False

    def affinity(self, track, detection, appearance):
        if track is None:
            return 0.
        prediction = track.predicted()
        current = detection.box
        distance = np.linalg.norm(center(prediction) - center(current)) / extent(prediction)
        ratio = extent(current) / extent(prediction)
        iou = float(overlap(current[None, :], prediction)[0])
        weak = detection.score < self.high
        if (not .52 < ratio < 1.85 or distance > (.43 if weak else .68) or
                (iou < (.21 if weak else .10) and distance > (.22 if weak else .35))):
            return 0.
        texture = max(0., float(track.template @ appearance))
        return .44 * iou + .28 * (1 - distance) + .17 * texture + .11 * detection.score

    def assignment(self, detections, appearances):
        scores = [[self.affinity(t, d, a) for d, a in zip(detections, appearances, strict=True)]
                  for t in self.tracks]
        choices = [[-1, *(i for i, score in enumerate(row) if score > 0.)] for row in scores]
        plans = []
        for a, b in product(*choices):
            if a >= 0 and a == b:
                continue
            quality = (scores[0][a] if a >= 0 else 0.) + (scores[1][b] if b >= 0 else 0.)
            plans.append((quality, a, b))
        plans.sort(reverse=True)
        quality, first, second = plans[0]
        self.ambiguous = False
        if all(track is not None for track in self.tracks):
            pa, pb = (track.predicted() for track in self.tracks)
            nearby = np.linalg.norm(center(pa) - center(pb)) < .78 * min(extent(pa), extent(pb))
            assigned = max(first, second)
            shared = (min(first, second) < 0 <= assigned and
                      min(scores[0][assigned], scores[1][assigned]) > 0.)
            disputed = any(q >= quality - .10 and a != first and
                           (a, b).count(-1) == (first, second).count(-1) for q, a, b in plans[1:])
            self.ambiguous = nearby and (shared or disputed)
        return [first, second]

    def on_start_side(self, box, gray):
        return (center(box)[0] >= gray.shape[1] / 2) == (self.side == "right")

    def find_pair(self, detections):
        strong = [d for d in detections if d.score >= self.high]
        for a, b in combinations(strong, 2):
            if (overlap(a.box[None, :], b.box)[0] < .24 and
                    np.linalg.norm(center(a.box) - center(b.box)) > .38 * min(extent(a.box), extent(b.box))):
                ordered = sorted((a, b), key=lambda d: center(d.box)[0], reverse=self.side == "right")
                return tuple(ordered)
        return None

    def find_original(self, detections, gray):
        leader, neighbor = self.tracks
        if leader is None or leader.hits < 2 or self.waited > self.single_recovery_window:
            return None
        predicted = leader.predicted()
        matches = []
        for candidate in detections:
            if candidate.score < self.high or overlap(candidate.box[None, :], predicted)[0] < .45:
                continue
            appearance = patch(gray, candidate.box)
            if float(leader.template @ appearance) < .42:
                continue
            score = self.affinity(leader, candidate, appearance)
            rival = self.affinity(neighbor, candidate, appearance)
            if score >= .54 and score > rival + .18:
                matches.append((score, candidate))
        matches.sort(key=lambda match: match[0], reverse=True)
        if matches and (len(matches) == 1 or matches[0][0] > matches[1][0] + .10):
            return matches[0][1]
        return None

    def end_recovery(self, kind):
        self.waiting_pair = self.ambiguous = False
        self.separated = self.pending_single = None
        self.waited = 0
        self.recovery = kind

    def reacquire_pair(self, detections, gray):
        self.ambiguous = True
        self.waited += 1
        current = self.find_pair(detections)
        single = self.find_original(detections, gray) if current is None else None
        if current is None and single is None and self.calls < 2 and all(track is not None for track in self.tracks):
            pa, pb = (track.predicted() for track in self.tracks)
            union = np.r_[np.minimum(pa[:2], pb[:2]), np.maximum(pa[2:], pb[2:])]
            x, y, right, bottom = expand_box(union, gray.shape, .38)
            if min(right - x, bottom - y) >= 40:
                self.calls += 1
                proposals = self.detector.retry_proposals(gray[y:bottom, x:right], minimum=self.high,
                                                          source="ROI", enhance=self.waited % 2 == 0)
                local = [d.translated(x, y) for d in proposals]
                current = self.find_pair(local)
                if current is None:
                    single = self.find_original(local, gray)
                if len(local) > len(self.candidates):
                    self.candidates = local
        if current is None and single is None and self.waited > self.single_recovery_window:
            strong = [d for d in detections if d.score >= self.high]
            if len(strong) == 1:
                single = strong[0]
        last_single = self.pending_single
        self.pending_single = single
        if single is not None and last_single is not None and overlap(single.box[None, :], last_single.box)[0] >= .48:
            slot = 0
            if self.waited > self.single_recovery_window:
                track = self.seed_single(single, gray)
                track.hits = 2
                slot = int(self.tracks[1] is track)
            else:
                leader, neighbor = self.tracks
                leader.missed += self.waited - 1
                leader.update(single, gray, self.high)
                if neighbor is not None:
                    neighbor.missed += self.waited
            self.end_recovery("SINGLE")
            return (single, None) if slot == 0 else (None, single)
        previous = self.separated
        self.separated = current
        if previous is None or current is None or any(
                overlap(a.box[None, :], b.box)[0] < .28 for a, b in zip(current, previous, strict=True)):
            return None, None
        self.tracks = [Track(d, gray) for d in current]
        for track in self.tracks:
            track.hits = 2
        self.end_recovery("PAIR")
        return current

    def audit(self, gray, index, assigned):
        track, neighbor = self.tracks[index], self.tracks[1 - index]
        current, other = assigned[index], assigned[1 - index]
        predicted = current.box if current is not None else track.predicted()
        roi = expand_box(predicted, gray.shape, .80)
        x, y, right, bottom = roi
        if min(right - x, bottom - y) < 40:
            return current
        self.calls += 1
        best_value = .40
        selected = current
        minimum = self.low if current is None else self.high
        region = gray[y:bottom, x:right]
        if current is None:
            proposals = self.detector.retry_proposals(region, minimum=minimum, source="ROI",
                                                      enhance=track.missed % 2 == 1)
        else:
            proposals = self.detector.proposals(region, minimum=minimum, source="ROI")
        for d in proposals:
            proposal = d.translated(x, y)
            if other is not None and not separate(proposal.box, other.box):
                continue
            if current is not None and overlap(proposal.box[None, :], current.box)[0] < .48:
                continue
            appearance = patch(gray, proposal.box)
            value = self.affinity(track, proposal, appearance)
            rival = self.affinity(neighbor, proposal, appearance)
            if value >= best_value and value > rival + .12:
                if current is None or proposal.score > current.score + .08:
                    best_value, selected = value, proposal
        return selected

    def seed_single(self, detection, gray):
        index = int(not self.on_start_side(detection.box, gray))
        track = Track(detection, gray)
        self.tracks = [None, None]
        self.tracks[index] = track
        return track

    def follow(self, track, gray, other):
        if (track.hits < 2 or track.missed >= self.flow_frames or self.previous_gray is None
                or self.previous_gray.shape != gray.shape):
            return None
        moved = follow_box(small_gray(self.previous_gray), small_gray(gray), track.box, gray.shape)
        if moved is None:
            return None
        box = clip_box(moved, gray.shape)
        if (np.any(box[2:] - box[:2] < 20) or np.linalg.norm(center(box) - center(track.box)) > .28 * extent(track.box)
                or (other is not None and not separate(box, other.box))
                or float(track.template @ patch(gray, box)) < .55):
            return None
        crop = None if track.crop_offset is None else clip_box(box + track.crop_offset, gray.shape)
        return Detection(box, track.score, "FLOW", crop_box=crop)

    def step(self, gray):
        primary, other = self.update(gray)
        self.previous_gray = gray
        self.operation_track = None
        if not self.ambiguous:
            if primary is not None:
                self.operation_track = self.tracks[0]
            elif other is not None:
                self.operation_track = self.tracks[1]
                return other, None
        return primary, other

    def update(self, gray):
        self.frame += 1
        self.calls = 1
        self.recovery = ""
        # A weak observation can continue one established hand only when it
        # agrees with both predicted motion and the last confident appearance.
        active = [t for t in self.tracks if t is not None]
        single = active[0] if len(active) == 1 and active[0].hits >= 3 and active[0].missed < 3 else None
        detections = self.detector.proposals(gray, minimum=.09 if single else self.low)
        if single is not None:
            predicted = single.predicted()
            detections = [d for d in detections if d.score >= self.low or (
                overlap(d.box[None, :], predicted)[0] >= .60
                and float(single.template @ patch(gray, d.box)) >= .45)]
        self.candidates = [d for d in detections if d.score >= self.high]
        if self.waiting_pair:
            return self.reacquire_pair(detections, gray)
        for index, track in enumerate(self.tracks):
            if track is not None and track.missed >= self.max_missed:
                self.tracks[index] = None
        if (all(t is None or t.hits < 2 or t.missed >= 2 for t in self.tracks) and
                not any(d.score >= self.high for d in detections)):
            self.calls += 1
            fallback_size = self.detector.config.get("fallback", {}).get("size", 256)
            enhance = self.try_highlight_retry
            retry = self.detector.retry_proposals(gray, minimum=self.low, size=fallback_size,
                                                  source="FULL256", enhance=enhance)
            if enhance:
                # A new track from enhanced pixels needs a corroborating box in the original frame.
                original_boxes = np.asarray([d.box for d in detections])
                retry = [d for d in retry if d.source != "LIGHT" or
                         (len(original_boxes) and overlap(original_boxes, d.box).max() >= .40)]
            detections = retry or detections
            self.candidates = [d for d in detections if d.score >= self.high]
            # Try a different input after a missed retry. A hit needs a second observation to confirm the track.
            self.try_highlight_retry = (any(d.source == "LIGHT" for d in self.candidates)
                                        or (not enhance and not self.candidates))
        else:
            self.try_highlight_retry = False
        if not any(self.tracks):
            pair = self.find_pair(detections)
            if pair is not None:
                self.tracks = [Track(d, gray) for d in pair]
            elif self.candidates:
                self.seed_single(self.candidates[0], gray)
            return None, None
        appearances = [patch(gray, d.box) for d in detections]
        first, second = self.assignment(detections, appearances)
        assigned = [detections[i] if i >= 0 else None for i in (first, second)]
        if self.ambiguous:
            self.waiting_pair = True
            return self.reacquire_pair(detections, gray)
        lead = self.tracks[0]
        index = int(self.tracks[1] is not None and
                    (lead is None or (assigned[0] is None and lead.missed >= self.flow_frames)))
        track = self.tracks[index]
        if track is not None and self.calls < 2 and (assigned[index] is None or self.frame % self.audit_period == 0):
            assigned[index] = self.audit(gray, index, assigned)
        flow = self.follow(track, gray, assigned[1 - index]) if track is not None and assigned[index] is None else None

        used = {i for i in (first, second) if i >= 0}
        new_pair = False
        for slot, current in enumerate(self.tracks):
            if current is not None:
                current.update(assigned[slot], gray, self.high)
                if slot == index and flow is not None:
                    current.box = flow.box
                    assigned[slot] = flow
                continue
            other = self.tracks[1 - slot]
            observation = assigned[1 - slot]
            for i, d in enumerate(detections):
                if i in used or d.score < self.high:
                    continue
                if other is not None and not separate(d.box, other.predicted()):
                    continue
                if other is not None and self.affinity(other, d, appearances[i]) > .32:
                    continue
                if observation is not None and not separate(d.box, observation.box):
                    continue
                if observation is None and (slot == 0) != self.on_start_side(d.box, gray):
                    continue
                self.tracks[slot] = Track(d, gray)
                assigned[slot] = d
                new_pair = observation is not None and observation.source != "FLOW"
                break

        if new_pair:
            first_x, second_x = (center(d.box)[0] for d in assigned)
            if (first_x < second_x and self.side == "right") or (first_x > second_x and self.side == "left"):
                self.tracks.reverse()
                assigned.reverse()
        return tuple(d if t is not None and t.hits >= 2 else None
                     for d, t in zip(assigned, self.tracks, strict=True))
