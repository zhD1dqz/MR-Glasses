"""Re-crop all accepted source hands at 192 pixels, reusing their original-frame labels."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from operator import itemgetter

import cv2
import numpy as np

from audit import HERE, ROOT
from landmarks import upright_affine


SOURCE = HERE/"student-full"
OUT = HERE/"student-192"
SIZE = 192
SPLITS = ("train","validation","test")


def crop_group(job):
    path, hands = job
    im = cv2.imdecode(np.fromfile(ROOT/path,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(f"Could not decode annotated original: {path}")
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    result = []
    for row,points in hands:
        mat = upright_affine(points,SIZE)
        crop = cv2.warpAffine(gray,mat,(SIZE,SIZE))
        xy = cv2.transform(points[None],mat)[0]
        result.append((row,crop,xy))
    return result


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    stats = json.loads((SOURCE/"label-summary.json").read_text("utf8"))
    sizes = {s:sum(stats[f"{m}:{s}:boxes_accepted"] for m in ("gray","rgb")) for s in SPLITS}
    progress = OUT/"crop-progress.json"
    previous = json.loads(progress.read_text("utf8")) if progress.exists() else None
    arrays,labels,points,modes = {},{},{},{}
    for s,n in sizes.items():
        for name,store,dtype,shape in (
            ("images",arrays,np.uint8,(n,1,SIZE,SIZE)), ("points",points,np.float32,(n,21,2)),
            ("pinch",labels,np.int8,(n,)), ("mode",modes,np.dtype("<U4"),(n,)),
        ):
            spec = OUT/f"{s}-{name}.npy"
            store[s] = np.lib.format.open_memmap(spec,mode="r+") if previous else np.lib.format.open_memmap(spec,mode="w+",dtype=dtype,shape=shape)
            if store[s].shape != shape or store[s].dtype != dtype:
                raise ValueError(f"Crop cache no longer matches the full annotation split: {spec}")
    offsets = previous["offsets"] if previous else dict.fromkeys(sizes,0)
    shards = sorted(SOURCE.glob("batch-??????.npz"))
    start = previous["next_shard"] if previous else 0
    started = time.monotonic()
    print("Preparing all source crops",sizes,flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index,shard in enumerate(shards[start:],start):
            with np.load(shard) as data:
                rows = list(map(json.loads,data["meta"]))
                jobs = [(path,list(group)) for path,group in groupby(zip(rows,data["orig"]),lambda item:item[0]["path"])]
                for frame in pool.map(crop_group,jobs):
                    for row,crop,xy in frame:
                        split = row["split"]
                        i = offsets[split]
                        arrays[split][i,0] = crop
                        points[split][i] = xy
                        labels[split][i] = row["pinch"]
                        modes[split][i] = row["mode"]
                        offsets[split] += 1
            if (index+1)%8==0 or index+1==len(shards):
                for store in (arrays,points,labels,modes):
                    for file in store.values():
                        file.flush()
                pending = progress.with_suffix(".tmp")
                pending.write_text(json.dumps(dict(next_shard=index+1,offsets=offsets)),"utf8")
                pending.replace(progress)
                print("recrop batches",index+1,"/",len(shards),offsets,"sec",round(time.monotonic()-started,1),flush=True)
    assert offsets == sizes
    (OUT/"crops-ready.json").write_text(json.dumps(sizes,indent=2),"utf8")


if __name__=="__main__":
    main()
