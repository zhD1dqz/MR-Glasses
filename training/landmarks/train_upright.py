"""Fine-tune the web student on upright palm-centred crops of the delivered originals."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from student_net import Student
from train_student import HERE,DATA,DEVICE,augment,evaluate
from label_student import crop_transform
from landmarks import upright_affine


def make_crop(job, size=128):
    row,local=job
    src=cv2.imdecode(np.fromfile(HERE.parent/row["path"],np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    points=cv2.transform(local[None],cv2.invertAffineTransform(crop_transform(row["box"])))[0]
    m=upright_affine(points,size)
    crop=cv2.warpAffine(src,m,(size,size))
    return crop[:,:,::-1],cv2.transform(points[None],m)[0]

def load_data(gray_only=False):
    parts={s:[[],[],[],[]] for s in ("train","validation","test")}
    with ThreadPoolExecutor(8) as pool:
        for file in sorted(DATA.glob("batch-*.npz")):
            with np.load(file) as z:
                meta=[json.loads(m) for m in z["meta"]]
                jobs=[(row,points) for row,points in zip(meta,z["xy"]) if not gray_only or row["mode"]=="gray"]
                for (row,_),(im,xy) in zip(jobs,pool.map(make_crop,jobs)):
                    if gray_only:
                        if not (np.array_equal(im[:,:,0],im[:,:,1]) and np.array_equal(im[:,:,1],im[:,:,2])):
                            raise ValueError(f"Grayscale sample has different color channels: {row['path']}")
                        im=im[:,:,:1].copy()
                    for dest,val in zip(parts[row["split"]],(im,xy,row["pinch"],row["mode"])):
                        dest.append(val)
    return {s:(torch.from_numpy(np.stack(i)).permute(0,3,1,2).to(DEVICE),
               torch.from_numpy(np.stack(p)).to(DEVICE),np.array(l),np.array(m)) for s,(i,p,l,m) in parts.items()}

def train():
    torch.manual_seed(2108)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=load_data()
    net=Student().to(DEVICE,memory_format=torch.channels_last)
    net.load_state_dict(torch.load(HERE/"student-best.pt",map_location=DEVICE,weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    axis=torch.arange(32,device=DEVICE)
    best=float("inf")
    for epoch in range(1,25):
        net.train()
        opt.param_groups[0]["lr"]=.00005+.00055*(1+math.cos(math.pi*epoch/24))/2
        images,pts,*_=data["train"]
        for ids in torch.randperm(len(images),device=DEVICE).split(64):
            x,y=augment(images[ids].float()/255,pts[ids])
            y=y/4
            delta=y[:,:,:,None]-axis
            target=(-(delta[:,:,0,None,:].square()+delta[:,:,1,:,None].square())/2.2).flatten(2).softmax(-1)
            weight=((y>=0)&(y<32)).all(-1).float()
            weight[:,[4,8]]*=2
            with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
                logits=net(x.contiguous(memory_format=torch.channels_last))
            loss=-((logits.float().flatten(2).log_softmax(-1)*target).sum(-1)*weight).sum()/weight.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        m=evaluate(net,data["validation"])[0]["all"]
        score=m["all_mean"]+m["tip_median"]
        if score<best:
            best=score
            torch.save(net.state_dict(),HERE/"web-upright.pt")
        print(epoch,m,flush=True)

if __name__=="__main__":train()
