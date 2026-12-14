"""Label every usable original hand box with MediaPipe, without frame subsampling."""
import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from audit import HERE, ROOT, rows, trusted
from landmarks import detect, teacher, upright_affine


def collect():
    groups = json.loads((ROOT/"image/retrain-20261207/data-summary.json").read_text("utf8"))["groups"]
    splits = {g:split for split, ids in groups.items() for g in ids}
    assert sum(map(len, groups.values())) == len(splits)
    tally, jobs = {}, []
    for mode, folder in (("gray", "黑白数据"), ("rgb", "彩色数据")):
        frames_csv, = [p for p in (ROOT/"数据"/folder).rglob("帧记录*.csv") if "backups" not in p.parts]
        hands_csv, = frames_csv.parent.glob("手部标注*.csv")
        base = frames_csv.parent/"原图" if mode == "rgb" else frames_csv.parent
        photos = {p.relative_to(base).as_posix() for d in base.iterdir() if d.name.isdigit() for p in d.glob("*.jpg")}
        frames = {}
        for row in rows(frames_csv):
            path = row["image_path"].replace("\\", "/")
            if path not in photos:
                continue
            previous = frames.setdefault(path, row)
            if splits[previous["group_id"]] != splits[row["group_id"]]:
                raise ValueError(f"Original is assigned to different splits: {path}")
        by_frame = defaultdict(dict)
        for row in rows(hands_csv):
            path = row["image_path"].replace("\\", "/")
            frame = frames.get(path)
            if frame is None:
                continue
            status = frame["status"]
            if status not in ("ok", "labeled", "labeled_with_omission"):
                continue
            if status != "labeled_with_omission" and not trusted(frame):
                continue
            if splits[row["group_id"]] != splits[frame["group_id"]]:
                raise ValueError(f"Hand and original are assigned to different splits: {path}")
            box = tuple(int(row[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
            x,y,u,v = box
            if not (0 <= x < u <= int(row["width"]) and 0 <= y < v <= int(row["height"])):
                continue
            valid = trusted(row)
            pinch = row["pinch"].lower()
            contact = int(pinch=="true") if pinch in ("true","false") and row.get("pinch_train_mask","").lower() not in ("0","false") else -1
            prior = by_frame[path].get(box)
            if prior is None or (valid and not prior[0]):
                by_frame[path][box] = (valid, contact)
        count = Counter(originals=len(photos))
        for path in sorted(photos):
            frame = frames.get(path)
            if frame is None:
                count["missing_frame_record"] += 1
                continue
            if frame["status"] == "no_hand":
                count["no_hand"] += 1
                continue
            boxes = by_frame.get(path, {})
            if not any(valid for valid, _ in boxes.values()):
                count["no_usable_box"] += 1
                continue
            group = frame["group_id"]
            split = splits[group]
            count["queued_frames"] += 1
            count[split+"_boxes"] += sum(valid for valid,_ in boxes.values())
            jobs.append(((base/path).relative_to(ROOT).as_posix(), mode, split, group, tuple(boxes.items())))
        tally[mode] = dict(count)
    return jobs, tally


def init():
    global model
    cv2.setNumThreads(1)
    model = teacher()


def annotated_hand(roi, origin, target, others):
    def match(points):
        matches = []
        for local in points:
            coords = np.float32(local+origin)
            if not np.isfinite(coords).all():
                continue
            fit = ((coords >= target[:2]) & (coords < target[2:])).all(axis=1)
            if fit.sum() < 17 or fit[[0,5,9,13,17]].sum() < 4:
                continue
            if any(((coords >= box[:2]) & (coords < box[2:])).all(axis=1).sum() > fit.sum()-4
                   for box in others):
                continue
            matches.append(coords)
        return matches[0] if len(matches) == 1 else None

    found = match(detect(model, roi))
    if found is not None:
        return found
    h,w = roi.shape[:2]
    return match([np.array([w-1,h-1])-p for p in detect(model, cv2.rotate(roi, cv2.ROTATE_180))])


def annotate(job):
    path, mode, split, group, boxes = job
    image = cv2.imdecode(np.fromfile(ROOT/path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        return [], "decode_failed"
    h,w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = []
    for i, (target, (valid, pinch)) in enumerate(boxes):
        if not valid:
            continue
        x,y,u,v = target
        pad = round(.30*max(u-x,v-y))
        left,top = max(x-pad,0),max(y-pad,0)
        roi = image[top:min(v+pad,h),left:min(u+pad,w)]
        if not roi.size:
            continue
        others = [item[0] for j,item in enumerate(boxes) if j != i]
        points = annotated_hand(roi, (left,top), target, others)
        if points is None:
            continue
        transform = upright_affine(points)
        xy = cv2.transform(points[None], transform)[0]
        if xy.min() < 0 or xy.max() >= 128:
            continue
        crop = cv2.warpAffine(gray, transform, (128,128))
        found.append((crop, xy, points, pinch, target))
    return found, "accepted" if found else "no_matching_landmarks"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reverse", action="store_true", help="Process the final batches first.")
    args = parser.parse_args()
    dest = HERE/"student-full"
    dest.mkdir(exist_ok=True)
    started = time.monotonic()
    jobs, tally = collect()
    config = dest/"inventory.json"
    previous = json.loads(config.read_text("utf8")) if config.exists() else None
    if previous is not None and previous != tally:
        raise ValueError("The source inventory changed since the resumable run began")
    config.write_text(json.dumps(tally, indent=2), "utf8")
    print(json.dumps(tally), flush=True)
    print("queued frames", len(jobs), "workers", args.workers, "CPUs", os.cpu_count(), flush=True)
    starts = range(0, len(jobs), 512)
    order = reversed(starts) if args.reverse else starts
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for start in order:
            chunk = jobs[start:start+512]
            path = dest/f"batch-{start:06}.npz"
            if path.exists():
                continue
            imgs,xy,original,meta = [], [], [], []
            outcome = Counter()
            for job,(result,status) in zip(chunk, pool.map(annotate, chunk, chunksize=8)):
                src,mode,split,group,boxes = job
                outcome[f"{mode}:{split}:frames_{status}"] += 1
                outcome[f"{mode}:{split}:boxes_attempted"] += sum(valid for _,(valid,_) in boxes)
                outcome[f"{mode}:{split}:boxes_accepted"] += len(result)
                for crop,points,image_points,pinch,box in result:
                    imgs.append(crop)
                    xy.append(points)
                    original.append(image_points)
                    meta.append(json.dumps(dict(path=src,mode=mode,split=split,group=group,pinch=pinch,box=box),ensure_ascii=False))
            pending = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(pending, img=np.asarray(imgs,np.uint8).reshape(-1,128,128),
                                xy=np.asarray(xy,np.float32).reshape(-1,21,2),
                                orig=np.asarray(original,np.float32).reshape(-1,21,2),
                                meta=np.asarray(meta,np.str_), outcome=json.dumps(outcome))
            pending.replace(path)
            print(start+len(chunk), "/", len(jobs), "accepted", len(imgs), "seconds", round(time.monotonic()-started,1), flush=True)
    totals = Counter()
    for start in starts:
        batch = dest/f"batch-{start:06}.npz"
        with np.load(batch) as data:
            totals.update(json.loads(str(data["outcome"])))
    (dest/"label-summary.json").write_text(json.dumps(dict(totals),indent=2), "utf8")
    print("labeled", json.dumps(dict(totals)), flush=True)


if __name__ == "__main__":
    main()
