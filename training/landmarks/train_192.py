"""Fine-tune the full-data student at 192 pixels and compare the same held-out hands."""
import argparse
import json

import numpy as np
import torch

from export_web import export_student, load_student
from prepare_192 import OUT, SIZE, SOURCE
from train_full import KEEP_FP32, onnx_points, train
from train_student import DEVICE, HERE
from train_web_upgrade import compare_points


def load_split(split):
    arrays = [np.load(OUT/f"{split}-{field}.npy",mmap_mode="r+") for field in ("images","points","pinch","mode")]
    return torch.from_numpy(arrays[0]),torch.from_numpy(arrays[1]),arrays[2],arrays[3]


def comparison_images():
    images,points,labels,modes = [],[],[],[]
    for shard in sorted(SOURCE.glob("batch-??????.npz")):
        with np.load(shard) as data:
            rows = list(map(json.loads,data["meta"]))
            ids = [i for i,row in enumerate(rows) if row["split"]=="test"]
            if ids:
                images.append(data["img"][ids,None])
                points.append(data["xy"][ids])
                labels.extend(rows[i]["pinch"] for i in ids)
                modes.extend(rows[i]["mode"] for i in ids)
    return torch.from_numpy(np.concatenate(images)),np.concatenate(points),np.array(labels),np.array(modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--evaluate-only",action="store_true")
    args = parser.parse_args()
    torch.manual_seed(45121)
    torch.set_num_threads(2)
    sizes = json.loads((OUT/"crops-ready.json").read_text("utf8"))
    settings = json.loads((HERE/"web/models/pinch.json").read_text("utf8"))
    candidate = OUT/"student.onnx"
    info = OUT/"training.json"
    if not args.evaluate_only:
        datasets = {s:load_split(s) for s in ("train","validation")}
        assert all(len(data[0])==sizes[s] for s,data in datasets.items())
        x,y,labels,modes = datasets["train"]
        if DEVICE=="cuda" and x.nbytes+y.nbytes+2**30 < torch.cuda.mem_get_info()[0]:
            try:
                datasets["train"] = (x.to(DEVICE),y.to(DEVICE),labels,modes)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        print("training crop storage",datasets["train"][0].device,flush=True)
        model = load_student(SOURCE/"best.pt")
        print("fine-tuning 192 on all accepted training crops",sizes,flush=True)
        epoch = train(model,datasets,settings,args.epochs,out=OUT,learning_rate=.0001)
        del datasets
        try:
            binary = export_student(model,KEEP_FP32,size=SIZE)
            precision = "mixed"
        except ValueError as exc:
            if str(exc)!="Grayscale ONNX coordinate mismatch":
                raise
            print("Mixed export fails coordinate check; using FP32",flush=True)
            binary = export_student(model,("/model/",),size=SIZE)
            precision = "fp32"
        candidate.write_bytes(binary)
        info.write_text(json.dumps(dict(best_epoch=epoch,epochs=args.epochs,storage=precision),indent=2),"utf8")
    report = dict(data=sizes,**json.loads(info.read_text("utf8")))
    before_x,before_xy,before_y,before_modes = comparison_images()
    after_x,after_xy,after_y,after_modes = load_split("test")
    assert np.array_equal(before_y,after_y) and np.array_equal(before_modes,after_modes)
    # Both affine transforms round in float32 before applying the translation.
    np.testing.assert_allclose(before_xy*1.5,after_xy.numpy(),rtol=0,atol=1e-3)
    for key,model,x,xy in (("128",SOURCE/"student.onnx",before_x,before_xy),
                            ("192",candidate,after_x,after_xy.numpy())):
        points = onnx_points(model,x)
        report[key] = {mode:compare_points(points[before_modes==mode],xy[before_modes==mode],
                                          before_y[before_modes==mode],before_modes[before_modes==mode],settings)
                       for mode in ("gray","rgb")}
        report[key]["model_bytes"] = model.stat().st_size
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2),"utf8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
