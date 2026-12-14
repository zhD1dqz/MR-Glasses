"""Prepare the current 数据 delivery for the existing grayscale models."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import cv2
import numpy as np

from model import INPUT_SIZE, crop_hand


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLITS = ("train", "validation", "test")


@dataclass(slots=True)
class Frame:
    path: Path
    source_name: str
    shape: tuple
    group: str
    sequence: str
    number: int
    modality: int
    expected: int
    complete: bool
    cached: bool
    hands: list = field(default_factory=list)
    invalid: int = 0


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def single_file(root, name):
    paths = [p for p in root.rglob(name) if "backups" not in p.parts]
    if len(paths) != 1:
        raise ValueError(f"Expected one {name} under {root}, found {len(paths)}")
    return paths[0]


def rr_cache():
    cache = HERE / "hand-yolo" / "data-hand-only"
    files = {}
    for split in SPLITS:
        with (cache / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = Path(row["path"]).name
                if key.startswith("RR"):
                    files[(row["group"], key)] = cache / "images" / split / row["image"]
    return files


def trusted(row):
    if row["omitted_unjudgeable"].lower() == "true":
        return False
    eligible = row["training_eligible"].lower()
    return eligible == "true" or eligible == "" and row["review"].lower() == "false"


def sequence_of(row):
    sequence = row.get("source_video", "").strip() or row["video_id"].strip()
    name = Path(sequence.replace("\\", "/")).stem.casefold()
    return re.sub(r"^v\d+__", "", name)


def collect(data):
    gathered = {}
    audit = Counter()
    cached_files = rr_cache()
    for modality, name in enumerate(("彩色数据", "黑白数据")):
        frames_csv = single_file(data / name, "帧记录_已完成.csv" if modality == 0 else "帧记录.csv")
        hands_csv = single_file(data / name, "手部标注_已完成.csv" if modality == 0 else "手部标注.csv")
        image_root = frames_csv.parent / "原图" if modality == 0 else frames_csv.parent
        by_name = {}
        for row in records(frames_csv):
            audit[f"frame_records_{name}"] += 1
            expected = int(row["hand_count"] or "0")
            status = row["status"]
            complete = status in {"labeled", "ok", "no_hand"} and trusted(row)
            partial = status == "labeled_with_omission" and expected > 0
            if not (complete or partial):
                audit["frame_ineligible"] += 1
                continue
            key = row["image_path"]
            image = image_root / key
            cached = not image.is_file()
            if cached:
                image = cached_files.get((row["group_id"], Path(key).name))
                if image is None or not image.is_file():
                    audit["missing_eligible_image"] += 1
                    continue
            by_name[key] = Frame(path=image, source_name=key,
                                 shape=(int(row["height"]), int(row["width"])),
                                 group=row["group_id"], sequence=sequence_of(row),
                                 number=int(row["source_frame"]), modality=modality,
                                 expected=expected, complete=complete, cached=cached)

        for row in records(hands_csv):
            audit[f"box_records_{name}"] += 1
            frame = by_name.get(row["image_path"])
            if frame is None:
                continue
            box = tuple(int(row[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
            x, y, right, bottom = box
            h, w = frame.shape
            if not trusted(row) or not (0 <= x < right <= w and 0 <= y < bottom <= h):
                frame.invalid += 1
                audit["box_ineligible_or_invalid"] += 1
                continue
            pinch = row["pinch"].lower()
            frame.hands.append((box, int(pinch == "true") if pinch in ("false", "true") else None))

        for frame in by_name.values():
            if frame.complete and (frame.invalid or len(frame.hands) != frame.expected):
                frame.complete = False
                audit["frame_has_incomplete_boxes"] += 1
            frame.hands = list(dict.fromkeys(frame.hands))
            if not frame.complete and not any(pinch is not None for _, pinch in frame.hands):
                audit["partial_frame_without_verified_crops"] += 1
                continue
            identity = frame.group, frame.sequence, frame.number
            prior = gathered.get(identity)
            if prior is not None:
                audit["duplicate_source_frame"] += 1
                if (prior.complete, not prior.cached, len(prior.hands)) >= (
                    frame.complete, not frame.cached, len(frame.hands)
                ):
                    continue
            gathered[identity] = frame
    return gathered.values(), audit


def relative_box(box, shape, reference):
    height, width = shape
    ph, pw = reference
    x, y, right, bottom = box
    x = min(pw - 1, round(x * pw / width))
    y = min(ph - 1, round(y * ph / height))
    right = max(x + 1, min(pw, round(right * pw / width)))
    bottom = max(y + 1, min(ph, round(bottom * ph / height)))
    return x, y, right, bottom


def produce(job):
    index, frame, images, labels = job
    try:
        pixels = cv2.imdecode(np.frombuffer(frame.path.read_bytes(), np.uint8),
                              cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    except OSError:
        pixels = None
    if pixels is None or (not frame.cached and pixels.shape != frame.shape):
        return frame, None, []
    if frame.cached and abs(pixels.shape[0] / pixels.shape[1] - frame.shape[0] / frame.shape[1]) > .01:
        return frame, None, []

    filename = None
    if frame.complete:
        ratio = 256 / max(pixels.shape)
        work = cv2.resize(pixels, (round(pixels.shape[1] * ratio), round(pixels.shape[0] * ratio)),
                          interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"Could not encode {frame.source_name}")
        filename = f"{index:06d}.jpg"
        (images / filename).write_bytes(encoded.tobytes())
        h, w = frame.shape
        boxes = [f"0 {(x+r)/(2*w):.8f} {(y+b)/(2*h):.8f} {(r-x)/w:.8f} {(b-y)/h:.8f}\n"
                 for (x, y, r, b), _ in frame.hands]
        (labels / f"{index:06d}.txt").write_text("".join(boxes), encoding="ascii")

    crops = [(crop_hand(pixels, relative_box(box, frame.shape, pixels.shape)), pinch)
             for box, pinch in frame.hands if pinch is not None]
    return frame, filename, crops


def pack(split, frames, output, pool):
    detection = output / "detection"
    images, labels = (detection / part / split for part in ("images", "labels"))
    crops_dir = output / "classification"
    for folder in (images, labels, crops_dir):
        folder.mkdir(parents=True, exist_ok=True)
    planned = sum(pinch is not None for frame in frames for _, pinch in frame.hands)
    crop_pixels = np.lib.format.open_memmap(crops_dir / f"{split}_images.npy", mode="w+",
                                           shape=(planned, INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    targets = np.empty((planned, 2), dtype=np.uint8)
    count = Counter()
    with (detection / f"{split}.txt").open("w", encoding="utf-8", newline="\n") as image_list, (
        detection / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
        for start in range(0, len(frames), 256):
            jobs = ((index, frames[index], images, labels)
                    for index in range(start, min(start + 256, len(frames))))
            for frame, filename, crops in pool.map(produce, jobs):
                if filename is None and not crops:
                    count["unreadable_or_empty"] += 1
                    continue
                modality = "gray" if frame.modality else "color"
                count["cached_frames_used"] += frame.cached
                if filename is not None:
                    image_list.write(f"./images/{split}/{filename}\n")
                    manifest.write(json.dumps({
                        "image": filename, "group": frame.group, "cached": frame.cached,
                        "source_name": frame.source_name, "modality": modality,
                        "hands": [box for box, _ in frame.hands], "shape": frame.shape,
                    }, ensure_ascii=False) + "\n")
                    count[f"{modality}_frames"] += 1
                    count["detection_frames"] += 1
                    count["detection_boxes"] += len(frame.hands)
                    count["no_hand_frames"] += not frame.hands
                for crop, pinch in crops:
                    index = count["pinch_crops"]
                    crop_pixels[index] = crop
                    targets[index] = pinch, frame.modality
                    count["pinch_crops"] += 1
                    count[f"{modality}_{'pinch' if pinch else 'open'}"] += 1
            if start % 8192 == 0 or start + 256 >= len(frames):
                print(f"{split}: {min(start+256, len(frames)):,}/{len(frames):,} source frames", flush=True)
    crop_pixels.flush()
    np.save(crops_dir / f"{split}_labels.npy", targets[:count["pinch_crops"]])
    count["stored_crop_capacity"] = planned
    return dict(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "数据")
    parser.add_argument("--output", type=Path, default=HERE / "retrain-20261207")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    marker = args.output / "data-summary.json"
    if marker.exists():
        parser.error(f"Already prepared: {marker}")
    groups = json.loads((HERE / "dataset" / "summary.json").read_text(encoding="utf-8"))["groups"]
    group_split = {group: split for split in SPLITS for group in groups[split]}
    cv2.setNumThreads(1)
    frames, audit = collect(args.source)
    partitions = defaultdict(list)
    for frame in frames:
        partitions[group_split[frame.group]].append(frame)
    print(json.dumps({"audit": dict(audit), "source_frames": {s: len(partitions[s]) for s in SPLITS}},
                     ensure_ascii=False), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        counts = {split: pack(split, partitions[split], args.output, pool) for split in SPLITS}
    summary = {"source": args.source.resolve().as_posix(), "audit": dict(audit), "groups": groups,
               "splits": counts, "samples": {s: counts[s]["pinch_crops"] for s in SPLITS}}
    content = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (args.output / "classification" / "summary.json").write_text(content, encoding="utf-8")
    (args.output / "detection" / "hand.yaml").write_text(
        "train: train.txt\nval: validation.txt\ntest: test.txt\nchannels: 1\nnames: [hand]\n", encoding="utf-8")
    marker.write_text(content, encoding="utf-8")
    print(content, flush=True)


if __name__ == "__main__":
    main()
