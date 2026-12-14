"""Fit geometry calibration on train groups, choose strategy and threshold on validation."""
import json
import io
import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from geometry import features,score
from train_student import HERE,DATA,DEVICE,read,confusion


def choose(train_xy,train_label,val_xy,val_label):
    scaler=StandardScaler()
    model=LogisticRegression(C=.25,max_iter=500)
    model.fit(scaler.fit_transform(features(train_xy)),train_label)
    learned=dict(method="geometry",mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                 coef=model.coef_[0].tolist(),bias=float(model.intercept_[0]))
    p=train_xy
    scale=np.maximum(np.linalg.norm(p[:,0]-p[:,9],axis=1),np.linalg.norm(p[:,5]-p[:,17],axis=1)).clip(1)
    extras=[np.linalg.norm(p[:,i]-p[:,j],axis=1)/scale for i in (4,8,12,16,20) for j in (0,2,5,9,13,17)]
    boosted=GradientBoostingClassifier(n_estimators=90,max_depth=3,min_samples_leaf=30,learning_rate=.07,random_state=21)
    boosted.fit(np.column_stack([features(p),*extras]),train_label)
    prior=train_label.mean()
    trees=dict(method="trees",bias=float(np.log(prior/(1-prior))),trees=[])
    for estimator in boosted.estimators_[:,0]:
        t=estimator.tree_
        trees["trees"].append(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,.07*t.value.ravel()]).round(7).tolist())
    candidates=[]
    for settings in [dict(method="distance"),learned,trees]:
        val=score(val_xy,settings)
        for t in np.unique(np.append(val[val>-999],max(val)+.01)):
            stats=confusion(-val,val_label,-t)
            if stats["fpr"]<=.20:
                candidates.append((stats["f1"],dict(**settings,threshold=float(t))))
    chosen=max(candidates,key=lambda c:c[0])[1]
    val=score(val_xy,chosen)
    strict=[(confusion(-val,val_label,-t),t) for t in np.unique(val[val>-999])]
    strict=[(c["f1"],t) for c,t in strict if c["fpr"]<=.1]
    chosen["strict_threshold"]=float(max(strict)[1]) if strict else float(max(val)+.01)
    return chosen


@torch.no_grad()
def main():
    data=read(sorted(DATA.glob("batch-*.npz")))
    model=torch.jit.load(io.BytesIO((HERE/"student-21.pt").read_bytes()),map_location=DEVICE).eval()
    records={}
    for s,(images,xy,l,modes) in data.items():
        pred=torch.cat([model(batch.float()/255) for batch in images.split(64)]).cpu().numpy()
        records[s]=(pred,xy.cpu().numpy(),l)
    report={}
    for idx,name in enumerate(["student","teacher"]):
        train,val=records["train"],records["validation"]
        settings=choose(train[idx],train[2],val[idx],val[2])
        report[name]={}
        for split in ("validation","test"):
            rec=records[split]
            raw=score(rec[idx],settings)
            report[name][split]=confusion(-raw,rec[2],-settings["threshold"])
        report[name]["rule"]=settings
    (HERE/"geometry-results.json").write_text(json.dumps(report,indent=2),"utf8")
    print({n:r["test"] for n,r in report.items()})


if __name__=="__main__":
    main()


