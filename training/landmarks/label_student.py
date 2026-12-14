"""Build reproducible teacher targets from the delivered images, split by acquisition group."""
import json
import random
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from audit import HERE, ROOT, rows, trusted

OUT = HERE / "student-data"
SIZE = 128


def crop_transform(box):
    x,y,u,v = box
    side = max(u-x,v-y)*1.36
    return np.float32([[SIZE/side,0,SIZE*(.5-(x+u)/2/side)],
                       [0,SIZE/side,SIZE*(.5-(y+v)/2/side)]])


def collect():
    groups=json.loads((ROOT/"image/retrain-20261207/data-summary.json").read_text("utf8"))["groups"]
    splits={g:s for s,items in groups.items() for g in items}
    rng=random.Random(2142)
    buckets=defaultdict(list)
    for mode,folder in [("rgb","彩色数据"),("gray","黑白数据")]:
        f,=[p for p in (ROOT/"数据"/folder).rglob("帧记录*.csv") if "backups" not in p.parts]
        base=f.parent/"原图" if mode=="rgb" else f.parent
        paths={p.relative_to(base).as_posix() for d in base.iterdir() if d.name.isdigit() for p in d.glob("*.jpg")}
        usable={r["image_path"] for r in rows(f) if r["image_path"] in paths and trusted(r) and r["status"] in ("ok","labeled")}
        by_frame=defaultdict(list)
        for r in rows(next(f.parent.glob("手部标注*.csv"))):
            if r["image_path"] in usable:
                by_frame[r["image_path"]].append(r)
        for key,rs in by_frame.items():
            boxes=[tuple(int(r[k]) for k in ("x_min","y_min","x_max","y_max")) for r in rs]
            for i,r in enumerate(rs):
                x,y,u,v=boxes[i]
                if not trusted(r) or min(u-x,v-y)<30 or r["wearer"].lower()!="true":
                    continue
                if r["pinch"].lower() not in ("true","false") or r.get("pinch_train_mask","").lower() in ("false","0"):
                    continue
                pinch=int(r["pinch"].lower()=="true")
                g=r["group_id"]
                buckets[(splits[g],g,mode,pinch)].append(dict(path=(base/key).relative_to(ROOT).as_posix(),
                    box=boxes[i],others=[b for j,b in enumerate(boxes) if i!=j],split=splits[g],group=g,
                    mode=mode,pinch=pinch,video=r["video_id"],frame=int(r["source_frame"])))
    jobs=[]
    for bucket in sorted(buckets):
        pool=buckets[bucket]
        rng.shuffle(pool)
        used=set()
        limit=200 if bucket[0]=="train" else 120
        for row in pool:
            key=row["video"],row["frame"]//10
            if key in used:
                continue
            used.add(key)
            jobs.append(row)
            if len(used)>=limit:
                break
    rng.shuffle(jobs)
    return jobs


def init():
    global model
    from landmarks import teacher
    cv2.setNumThreads(1)
    model=teacher()


def label(r):
    from landmarks import detect
    frame=cv2.imdecode(np.frombuffer((ROOT/r["path"]).read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        return None
    x,y,u,v=r["box"]
    margin=round(.3*max(u-x,v-y))
    a,b=max(0,x-margin),max(0,y-margin)
    roi=frame[b:v+margin,a:u+margin]
    points=detect(model,roi)
    if not points:
        points=[np.array([roi.shape[1]-1,roi.shape[0]-1])-p for p in detect(model,cv2.rotate(roi,cv2.ROTATE_180))]
    fits=[]
    for p in points:
        p=p+[a,b]
        def inside(box):
            return ((p>=box[:2]) & (p<box[2:])).all(axis=1)
        mask=inside(r["box"])
        if mask.mean()<.8 or mask[[0,5,9,13,17]].sum()<4:
            continue
        if any(inside(box).mean()>mask.mean()-.18 for box in r["others"]):
            continue
        fits.append(p)
    if len(fits)!=1:
        return None
    m=crop_transform(r["box"])
    xy=cv2.transform(np.float32([fits[0]]),m)[0]
    if xy.min()<0 or xy.max()>=SIZE:
        return None
    crop=cv2.warpAffine(frame,m,(SIZE,SIZE))
    return crop,xy


def main():
    OUT.mkdir(exist_ok=True)
    jobs=collect()
    print("attempts",len(jobs),flush=True)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for start in range(0,len(jobs),512):
            dest=OUT/f"batch-{start:05}.npz"
            if dest.exists():
                continue
            chunk=jobs[start:start+512]
            images,labels,meta=[],[],[]
            for row,res in zip(chunk,pool.map(label,chunk,chunksize=8)):
                if res is not None:
                    img,xy=res
                    images.append(img)
                    labels.append(xy)
                    meta.append(json.dumps(row,ensure_ascii=False))
            tmp=dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,img=np.array(images),xy=np.array(labels),meta=meta)
            tmp.replace(dest)
            print(start,len(images),flush=True)
    (OUT/"attempts.json").write_text(json.dumps(dict(Counter(j["split"] for j in jobs))),"utf8")


if __name__=="__main__":
    main()
