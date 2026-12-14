"""Fit the contact rule using only upright student predictions and existing contact labels."""
import json
import cv2
import numpy as np
import torch
from fit_geometry import choose
from train_student import HERE,DEVICE,confusion
from train_upright import load_data
from student_net import Student,Deploy
from geometry import score

if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=load_data()
    net=Student()
    net.load_state_dict(torch.load(HERE/"web-upright.pt",weights_only=True,map_location="cpu"))
    model=Deploy(net).eval().to(DEVICE)
    with torch.no_grad():
        pts={s:torch.cat([model(b.float()/255) for b in d[0].split(64)]).cpu().numpy() for s,d in data.items()}
    settings=choose(pts["train"],data["train"][2],pts["validation"],data["validation"][2])
    print(settings["method"],confusion(-score(pts["test"],settings),data["test"][2],-settings["threshold"]),flush=True)
    (HERE/"web-upright-rule.json").write_text(json.dumps(settings,separators=(",",":")),"utf8")
