"""Train an IoU head on the frozen grayscale YOLO regression features."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from pack_compact import V5, onnx_messages
from ultralytics import YOLO

RUN = V5 / "retrain-20261207"
DATA = RUN / "detection"
BASE = RUN / "deploy-4mb"
OUT = RUN / "yolo-quality"
STRIDES = (8, 16, 32)


def read_frame(row, folder, size):
    image = cv2.imdecode(np.fromfile(folder / row["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = image.shape
    ratio = size / max(w, h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (size-rw)//2, (size-rh)//2
    frame = np.full((size, size), 114, np.uint8)
    frame[y:y+rh, x:x+rw] = cv2.resize(image, (rw, rh))
    oh, ow = row["shape"]
    boxes = np.asarray(row["hands"], np.float32).reshape(-1, 4)
    return frame, boxes * [rw/ow, rh/oh, rw/ow, rh/oh] + [x,y,x,y]


def targets(xywh, boxes):
    center, size = xywh.chunk(2, dim=-1)
    lo, hi = (center-size/2)[:, :, None], (center+size/2)[:, :, None]
    gt = boxes[:, None]
    inter = (torch.minimum(hi, gt[..., 2:])-torch.maximum(lo, gt[..., :2])).clamp_min(0).prod(-1)
    union = size.prod(-1)[:, :, None] + (gt[..., 2:]-gt[..., :2]).prod(-1) - inter
    return (inter/union.clamp_min(1e-6)).amax(-1)


@torch.no_grad()
def extract(detector, features, split, device):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    folder = DATA / "images" / split
    parts = [[], [], []]
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(rows), 96):
            size = 256 if split == "train" and start//96 % 4 == 3 else 192
            batch = list(pool.map(lambda row: read_frame(row, folder, size), rows[start:start+96]))
            n = len(batch)
            images = np.stack([im for im, _ in batch])
            truth = np.zeros((n,max(1,max(len(b) for _,b in batch)),4),np.float32)
            for i, (_, boxes) in enumerate(batch):
                truth[i,:len(boxes)] = boxes
            with torch.autocast(device.type, enabled=device.type=="cuda"):
                pred, _ = detector(torch.from_numpy(images[:,None]).to(device).float()/255)
            truth = torch.from_numpy(truth).to(device)
            offset = 0
            for level in range(3):
                feat = features[level].flatten(2)
                seg = pred[:, :, offset:offset+feat.shape[2]].float()
                offset += feat.shape[2]
                conf, ids = seg[:,4].topk(8)
                boxes = seg[:,:4].gather(2,ids[:,None].expand(-1,4,-1)).transpose(1,2)
                iou = targets(boxes,truth)
                vec = feat.gather(2,ids[:,None].expand(-1,feat.shape[1],-1)).transpose(1,2)
                parts[level].append(torch.cat((vec.float(),conf[:,:,None],iou[:,:,None]),2).cpu().half())
            if start % 24000 == 0:
                print(split,start,"/",len(rows),flush=True)
    return [torch.cat(p) for p in parts]


def learn(heads, train, device):
    for layer, samples in zip(heads, train, strict=True):
        data = samples.flatten(0,1).to(device).float()
        optimizer = torch.optim.AdamW(layer.parameters(),lr=.002)
        for _ in range(5):
            for ids in torch.randperm(len(data),device=device).split(4096):
                batch = data[ids]
                pred = layer(batch[:,:-2]).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(pred,batch[:,-1],reduction="none")
                weights = .15 + batch[:,-2].clamp(0,1)
                optimizer.zero_grad(set_to_none=True)
                ((loss*weights).sum()/weights.sum()).backward()
                optimizer.step()


@torch.no_grad()
def evaluate(heads, samples, blend):
    quality, confidence, target = [], [], []
    for head, data in zip(heads, samples, strict=True):
        data = data.float()
        quality.append(head(data[:,:,:-2]).squeeze(-1).sigmoid())
        confidence.append(data[:,:,-2])
        target.append(data[:,:,-1])
    q, conf, iou = (torch.cat(x,dim=1) for x in (quality,confidence,target))
    valid = conf>=.34
    rank = (conf*(1-blend+blend*q)).masked_fill(~valid,-1)
    ix = rank.argmax(1,keepdim=True)
    picked = iou.gather(1,ix)[valid.any(1)]
    return {"eligible_frames":int(len(picked)), "mean_top1_iou":float(picked.mean()),
            "top1_iou50":int((picked>=.5).sum()),"top1_iou75":int((picked>=.75).sum()),
            "quality_mae_on_candidates":float((q-iou).abs()[valid].mean())}


def export(heads):
    proto = onnx_messages()()
    proto.ParseFromString((BASE/"hand-yolo.onnx").read_bytes())
    g = proto.graph
    def node(kind, inputs, out, axis=None):
        op = g.node.add(name="Q/"+out,op_type=kind,input=inputs,output=[out])
        if axis is not None:
            op.attribute.add(name="axis",type=2,i=axis)
    def const(name, array, dtype=1):
        g.initializer.add(name=name,dims=array.shape,data_type=dtype,raw_data=array.tobytes())
    const("qshape",np.array([0,1,-1],np.int64),7)
    levels=[]
    for i, head in enumerate(heads):
        suffix=f".cv2.{i}.2.weight"
        feature, = [n.input[0] for n in g.node if n.op_type=="Conv" and n.input[1].endswith(suffix)]
        for j in (0,2):
            prefix=f"q{i}_{j}"
            layer=head[j]
            const(prefix+"w",layer.weight.detach().numpy()[:,:,None,None].copy())
            const(prefix+"b",layer.bias.detach().numpy())
            node("Conv",[feature,prefix+"w",prefix+"b"],prefix)
            feature=prefix+"act"
            node("Relu" if j==0 else "Sigmoid",[prefix],feature)
        levels.append(prefix+"flat")
        node("Reshape",[feature,"qshape"],levels[-1])
    node("Concat",levels,"quality",axis=2)
    node("Concat",[g.output[0].name,"quality"],"boxes_with_quality",axis=1)
    g.output[0].name="boxes_with_quality"
    g.output[0].type.tensor_type.shape.dim[1].dim_value=6
    return proto.SerializeToString()


def main():
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=YOLO(str(RUN/"yolo/weights/best.pt")).model.float().eval().fuse(verbose=False).to(device)
    head=model.model[-1]
    features={}
    def capture(level):
        def hook(module,args):
            features[level]=args[0]
        return hook
    for level, tower in enumerate(head.cv2):
        tower[-1].register_forward_pre_hook(capture(level))
    heads=nn.ModuleList([nn.Sequential(nn.Linear(t[-1].in_channels,12),nn.ReLU(),nn.Linear(12,1))
                         for t in head.cv2]).to(device)
    training=extract(model,features,"train",device)
    learn(heads,training,device)
    del training
    heads.cpu().eval()
    validation=extract(model,features,"validation",device)
    trials={a:evaluate(heads,validation,a) for a in (0.,.25,.50,.75)}
    blend=max(trials,key=lambda a:trials[a]["mean_top1_iou"])
    test=extract(model,features,"test",device)
    report={"validation":trials,"blend":blend,"test_before":evaluate(heads,test,0),
            "test_after":evaluate(heads,test,blend)}
    packed=export(heads)
    total=len(packed)+(BASE/"pinch-v5-image.onnx").stat().st_size
    if len(packed)>2_000_000 or total>4_000_000:
        raise ValueError(f"Model budget exceeded: {len(packed)}, {total}")
    session=ort.InferenceSession(packed,providers=["CPUExecutionProvider"])
    original=ort.InferenceSession((BASE/"hand-yolo.onnx").read_bytes(),providers=["CPUExecutionProvider"])
    model.cpu()
    with torch.no_grad():
        for size in (192,256):
            x=torch.rand(1,1,size,size)
            model(x)
            q=torch.cat([h(features[i].permute(0,2,3,1)).sigmoid().flatten() for i,h in enumerate(heads)])
            actual,=session.run(None,{"images":x.numpy()})
            np.testing.assert_array_equal(original.run(None,{"images":x.numpy()})[0],actual[:,:5])
            np.testing.assert_allclose(q.numpy(),actual[0,5],atol=.0001,rtol=.0005)
    OUT.mkdir(exist_ok=True)
    temp=OUT/"hand-yolo.partial.onnx"
    temp.write_bytes(packed)
    temp.replace(OUT/"hand-yolo.onnx")
    conf=json.loads((BASE/"hand-yolo.json").read_text(encoding="utf-8"))
    conf.update(output="boxes_with_quality",quality_blend=blend)
    (OUT/"hand-yolo.json").write_text(json.dumps(conf,indent=2),encoding="utf-8")
    report.update(detector_bytes=len(packed),combined_bytes=total)
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
