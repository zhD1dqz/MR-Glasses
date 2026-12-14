"""Train the one-channel student on all accepted grayscale and color annotations."""
import argparse
import json
import math
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch.nn import functional as F

from export_web import export_student
from student_net import Student
from train_student import DEVICE, HERE, augment
from train_web_upgrade import assess, compare_points


OUT = HERE/"student-full"
KEEP_FP32 = (
    "/model/s32", "/model/s16", "/model/head",
    "/model/s8/s8.0/s8.0.0/Conv", "/model/s8/s8.1/net/net.0/net.0.0/Conv",
)


def load_data():
    summary = json.loads((OUT/"label-summary.json").read_text("utf8"))
    sizes = {s:sum(summary.get(f"{m}:{s}:boxes_accepted",0) for m in ("gray","rgb"))
             for s in ("train","validation","test")}
    required = sum(sizes.values())*128*128
    keep_on_gpu = DEVICE=="cuda" and required+2*2**30 < torch.cuda.mem_get_info()[0]
    storage = DEVICE if keep_on_gpu else "cpu"
    print("training crop storage",storage,sizes,flush=True)
    parts = {s:(torch.empty((n,1,128,128),dtype=torch.uint8,device=storage),
                torch.empty((n,21,2),device=storage),np.empty(n,np.int8),np.empty(n,dtype="<U4"))
             for s,n in sizes.items()}
    offsets = {s:0 for s in sizes}
    for shard in sorted(OUT.glob("batch-*.npz")):
        with np.load(shard) as data:
            rows = list(map(json.loads,data["meta"]))
            ims,xy = data["img"],data["xy"]
            for s,(images,points,labels,modes) in parts.items():
                indices = [i for i,row in enumerate(rows) if row["split"]==s]
                if not indices:
                    continue
                start = offsets[s]
                end = start+len(indices)
                images[start:end].copy_(torch.from_numpy(ims[indices,None]))
                points[start:end].copy_(torch.from_numpy(xy[indices]))
                labels[start:end] = [rows[i]["pinch"] for i in indices]
                modes[start:end] = [rows[i]["mode"] for i in indices]
                offsets[s] = end
    assert offsets == sizes
    return parts


def select_mode(data, mode):
    x,y,labels,modes = data
    indices = np.flatnonzero(modes==mode)
    selection = torch.as_tensor(indices,device=x.device)
    return x[selection].to(DEVICE),y[selection].to(DEVICE),labels[indices],modes[indices]


def train(net, data, settings, epochs, out=OUT, learning_rate=.0002):
    net = net.to(DEVICE,memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(),lr=learning_rate)
    images,points,_,modes = data["train"]
    size = images.shape[-1]
    axis = torch.arange(size//4,device=DEVICE)
    modality_weight = torch.from_numpy(np.where(modes=="gray",1.,.75).astype(np.float32)).to(images.device)
    validation = select_mode(data["validation"],"gray")
    print("gray validation before training",assess(net,validation,settings),flush=True)
    best = float("inf")
    chosen = None
    for epoch in range(1,epochs+1):
        start = time.monotonic()
        optimizer.param_groups[0]["lr"] = learning_rate*(.1+.9*(1+math.cos(math.pi*(epoch-1)/epochs))/2)
        net.train()
        for ids in torch.randperm(len(images),device=images.device).split(64):
            x,y = augment(images[ids].to(DEVICE).float()/255,points[ids].to(DEVICE))
            delta = y[...,None]/4-axis
            target = (-(delta[:,:,0,None,:].square()+delta[:,:,1,:,None].square())/2.2).flatten(2).softmax(-1)
            weight = ((y>=0)&(y<size)).all(-1).float()
            weight *= modality_weight[ids].to(DEVICE)[:,None]
            weight[:,[4,8]] *= 3
            with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
                heat = net(x.contiguous(memory_format=torch.channels_last))
            errors = -(heat.float().flatten(2).log_softmax(-1)*target).sum(-1)
            loss = (errors*weight).sum()/weight.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        metrics = assess(net,validation,settings)
        objective = metrics["all_mean"]+metrics["tip_median"]+.25*metrics["tip_p90"]
        if objective<best:
            best, chosen = objective, epoch
            temp = out/"trained.tmp"
            torch.save(net.state_dict(),temp)
            temp.replace(out/"best.pt")
        print(epoch,round(time.monotonic()-start,1),metrics,flush=True)
    net.load_state_dict(torch.load(out/"best.pt",map_location=DEVICE,weights_only=True))
    return chosen


def onnx_points(model, images):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(model.read_bytes(),opts,providers=["CPUExecutionProvider"])
    predictions = []
    for index,photo in enumerate(images,1):
        x = np.asarray(photo.numpy()[None],np.float32)/255
        xy, = session.run(None,{"gray":x})
        predictions.append(xy[0])
        if index%2048==0:
            print(model.parent.name,"test predictions",index,"/",len(images),flush=True)
    return np.stack(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=16)
    parser.add_argument("--evaluate-only",action="store_true",help="Evaluate the exported ONNX already in the output folder.")
    args = parser.parse_args()
    torch.manual_seed(45121)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = load_data()
    previous = HERE/"student-gray"
    settings = json.loads((HERE/"web/models/pinch.json").read_text("utf8"))
    candidate = OUT/"student.onnx"
    epoch_file = OUT/"best-epoch.txt"
    epoch = int(epoch_file.read_text("ascii")) if epoch_file.exists() else None
    if not args.evaluate_only:
        net = Student.from_state_dict(torch.load(previous/"best.pt",map_location="cpu",weights_only=True))
        print("training by source",dict(zip(*map(list,np.unique(data["train"][3],return_counts=True)))),flush=True)
        epoch = train(net,data,settings,args.epochs)
        epoch_file.write_text(str(epoch),"ascii")
        candidate.write_bytes(export_student(net,KEEP_FP32))
    report = dict(best_epoch=epoch,training_examples=len(data["train"][0]),model_bytes=candidate.stat().st_size)
    images,truth,labels,modes = data["test"]
    images = images.cpu()
    truth = truth.cpu().numpy()
    for key,model in (("previous",previous/"student.onnx"),("full",candidate)):
        points = onnx_points(model,images)
        report[key] = {mode:compare_points(points[modes==mode],truth[modes==mode],labels[modes==mode],
                                          modes[modes==mode],settings) for mode in ("gray","rgb")}
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2),"utf8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
