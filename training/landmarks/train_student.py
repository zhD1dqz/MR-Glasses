"""Train on completed pseudo-label shards; choose weights using validation only."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from student_net import Student, Deploy, decode

HERE=Path(__file__).resolve().parent
DATA=HERE/"student-data"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def read(files):
    parts={s:[[],[],[],[]] for s in ["train","validation","test"]}
    for file in files:
        with np.load(file) as z:
            meta=[json.loads(r) for r in z["meta"]]
            imgs,xy=z["img"],z["xy"]
            for s,(ims,pts,labels,modes) in parts.items():
                ids=[i for i,r in enumerate(meta) if r["split"]==s]
                if ids:
                    ims.append(imgs[ids,...,::-1].copy())
                    pts.append(xy[ids])
                    labels.extend(meta[i]["pinch"] for i in ids)
                    modes.extend(meta[i]["mode"] for i in ids)
    return {s:(torch.from_numpy(np.concatenate(i)).permute(0,3,1,2).to(DEVICE),
               torch.from_numpy(np.concatenate(p)).to(DEVICE),np.array(l),np.array(m)) for s,(i,p,l,m) in parts.items()}


def augment(x,y):
    n=len(x)
    def jitter():
        return torch.rand(n,device=x.device)*2-1
    angle=jitter()*.65
    sc=1+jitter()*.15
    flip=torch.sign(jitter())
    a,b=angle.cos()*sc,angle.sin()*sc
    tx,ty=jitter()*.13,jitter()*.13
    mat=torch.stack([a*flip,-b,tx,b*flip,a,ty],1).reshape(n,2,3)
    grid=F.affine_grid(mat,x.shape,align_corners=False)
    x=F.grid_sample(x,grid,align_corners=False)
    half=x.shape[-1]/2
    target=(y+.5)/half-1
    target=torch.bmm(target-mat[:,:,2].unsqueeze(1),torch.linalg.inv(mat[:,:,:2]).transpose(1,2))
    gain=(1+jitter()*.3)[:,None,None,None]
    return (x*gain+jitter()[:,None,None,None]*.09).clamp(0,1),(target+1)*half-.5


def ratio(x):
    n=np.linalg.norm
    palm=np.maximum(n(x[:,0]-x[:,9],axis=1),n(x[:,5]-x[:,17],axis=1)).clip(1)
    return n(x[:,4]-x[:,8],axis=1)/palm,palm


@torch.no_grad()
def evaluate(model,data):
    images,xy,labels,modes=data
    pred=torch.cat([decode(model(x.float()/255)).cpu() for x in images.split(96)]).numpy()
    truth=xy.cpu().numpy()
    teacher,palm=ratio(truth)
    student,_=ratio(pred)
    err=np.linalg.norm(pred-truth,axis=-1)/palm[:,None]
    def metrics(mask):
        tips=err[mask][:,[4,8]]
        return dict(n=int(sum(mask)),all_mean=float(err[mask].mean()),tip_median=float(np.median(tips)),
                    tips_pck_20=float((tips<=.2).mean()),both_tips_pck_20=float((tips<=.2).all(1).mean()))
    return {s:metrics(mask) for s,mask in [("all",np.ones(len(modes),bool)),("rgb",modes=="rgb"),("gray",modes=="gray")]},student,teacher,labels


def confusion(ratio,labels,t):
    pos=ratio<=t
    tp=int(sum(pos & (labels==1)))
    fp=int(sum(pos & (labels==0)))
    fn=int(sum(~pos & (labels==1)))
    tn=int(sum(~pos & (labels==0)))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn),fpr=fp/max(1,fp+tn))


def threshold(ratio,labels):
    # Limit false triggers on the held-out validation negatives.
    choices=[(confusion(ratio,labels,t),float(t)) for t in np.arange(.02,.51,.005)]
    return max((p for p in choices if p[0]["fpr"]<=.10),key=lambda p:p[0]["f1"],default=choices[0])[1]


def main():
    torch.manual_seed(2104)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    net=Student().to(DEVICE,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0018)
    axis=torch.arange(32,device=DEVICE)
    if not (DATA/"attempts.json").exists():
        raise RuntimeError("Run label_student.py to completion before training.")
    data=read(sorted(DATA.glob("batch-[0-9][0-9][0-9][0-9][0-9].npz")))
    best=float("inf")
    for epoch in range(1,61):
        opt.param_groups[0]["lr"]=.00008+.0017*(1+math.cos(math.pi*epoch/60))/2
        net.train()
        images,points,_,_=data["train"]
        for ids in torch.randperm(len(images),device=DEVICE).split(64):
            x,y=augment(images[ids].float()/255,points[ids])
            y=y/4
            dx=(y[:,:,0,None]-axis).square()
            dy=(y[:,:,1,None]-axis).square()
            target=(-(dx.unsqueeze(2)+dy.unsqueeze(3))/2.4).flatten(2).softmax(-1)
            valid=((y>=0)&(y<=31.5)).all(-1).float()
            valid[:,[4,8]]*=1.6
            with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
                logits=net(x.contiguous(memory_format=torch.channels_last))
            logprob=logits.float().flatten(2).log_softmax(-1)
            loss=-((logprob*target).sum(-1)*valid).sum()/valid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        metrics,*_=evaluate(net,data["validation"])
        score=metrics["all"]["all_mean"]+metrics["all"]["tip_median"]
        print(epoch,len(images),metrics["all"],flush=True)
        if score<best:
            best=score
            torch.save(net.state_dict(),HERE/"student-best.pt")
    export(net,data)


def export(net,data):
    net.load_state_dict(torch.load(HERE/"student-best.pt",map_location=DEVICE,weights_only=True))
    net.eval()
    _,sv,tv,lv=evaluate(net,data["validation"])
    st,tt=threshold(sv,lv),threshold(tv,lv)
    results=dict(train_count=len(data["train"][0]),threshold=st,teacher_threshold=tt)
    for split in ("validation","test"):
        metrics,s,t,l=evaluate(net,data[split])
        results[split]=dict(position=metrics,student_pinch=confusion(s,l,st),teacher_pinch=confusion(t,l,tt))
    net.cpu()
    path=HERE/"student-21.pt"
    compiled=torch.jit.freeze(torch.jit.trace(Deploy(net).eval(),torch.zeros(1,3,128,128)))
    path.write_bytes(compiled.save_to_buffer())
    results["student_bytes"]=path.stat().st_size
    if results["student_bytes"]+1987804>4_000_000:
        raise ValueError("Deployment exceeds budget")
    (HERE/"student-results.json").write_text(json.dumps(results,indent=2),"utf8")
    print(results,flush=True)


if __name__=="__main__":
    main()



