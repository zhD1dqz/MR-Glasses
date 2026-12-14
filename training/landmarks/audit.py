"""Audit only delivered originals and sample trusted wearer crops from training groups."""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def trusted(row):
    return (row["omitted_unjudgeable"].lower() != "true" and
            (row["training_eligible"].lower() == "true" or
             (not row["training_eligible"] and row["review"].lower() == "false")))


def audit():
    report, sample = {}, []
    groups = json.loads((ROOT / "image/retrain-20261207/data-summary.json").read_text("utf8"))["groups"]
    rng = random.Random(2121)
    for mode, folder in [("RGB", "彩色数据"), ("gray", "黑白数据")]:
        frame_csv, = [p for p in (ROOT / "数据" / folder).rglob("帧记录*.csv") if "backups" not in p.parts]
        hand_csv, = frame_csv.parent.glob("手部标注*.csv")
        images = frame_csv.parent / "原图" if mode == "RGB" else frame_csv.parent
        paths = {p.relative_to(images).as_posix() for d in images.iterdir() if d.name.isdigit() for p in d.glob("*.jpg")}
        counts = Counter(original_jpg=len(paths))
        frames, identities, checked = {}, set(), set()
        for r in rows(frame_csv):
            counts["frame_rows"] += 1
            key = r["image_path"].replace("\\", "/")
            if key not in paths:
                counts["missing_rows"] += 1
                continue
            checked.add(key)
            if not trusted(r) or r["status"] not in ("labeled", "ok", "no_hand"):
                continue
            seq = re.sub(r"^v\d+__", "", Path(r.get("source_video") or r["video_id"]).stem.casefold())
            identity = (r["group_id"], seq, r["source_frame"])
            if identity in identities:
                continue
            identities.add(identity)
            frames[key] = r["hand_count"]
        counts.update(matched_originals=len(checked), eligible_unique_frames=len(frames))
        pools, used = defaultdict(list), set()
        for r in rows(hand_csv):
            counts["box_rows"] += 1
            key = r["image_path"].replace("\\", "/")
            if key not in frames or not trusted(r):
                continue
            box = [int(r[k]) for k in ("x_min","y_min","x_max","y_max")]
            x,y,u,v = box
            if not (0 <= x < u <= int(r["width"]) and 0 <= y < v <= int(r["height"])):
                continue
            counts["eligible_boxes"] += 1
            used.add(key)
            label = r["pinch"].lower()
            if r.get("pinch_train_mask","").lower() in ("false","0") or label not in ("true","false"):
                continue
            counts["pinch_"+label] += 1
            if r["group_id"] in groups["train"] and r["wearer"].lower()=="true":
                pools[label].append(dict(mode=mode, path=(images/key).relative_to(ROOT).as_posix(), box=box,
                    pinch=label=="true", group=r["group_id"], video=r["video_id"], frame=r["source_frame"], hands=int(frames[key])))
        for pool in pools.values():
            sample.extend(rng.sample(pool,min(32,len(pool))))
        counts["frames_with_eligible_boxes"] = len(used)
        report[mode] = dict(counts)
    for name,data in [("inventory",report),("sample",sample)]:
        (HERE/(name+".json")).write_text(json.dumps(data,indent=2,ensure_ascii=False),"utf8")
    print(report)


if __name__=="__main__":
    audit()
