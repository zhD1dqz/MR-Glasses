"""All contact evidence comes from 2D landmark geometry."""
import numpy as np


def features(points):
    p=np.asarray(points,dtype=np.float64).reshape(-1,21,2)
    norm=lambda v: np.linalg.norm(v,axis=-1)
    scale=np.maximum(norm(p[:,0]-p[:,9]),norm(p[:,5]-p[:,17])).clip(1)
    def d(a,b):
        return norm(p[:,a]-p[:,b])/scale
    def angle(a,b,c):
        u,v=p[:,a]-p[:,b],p[:,c]-p[:,b]
        return (u*v).sum(-1)/(norm(u)*norm(v)).clip(1e-6)
    distances=np.stack([d(a,b) for a,b in [(4,8),(4,7),(3,8),(3,7),(4,5),(8,5),(4,17),(8,0),(4,12),(8,12)]],1)
    angles=np.stack([angle(2,3,4),angle(5,6,8),angle(6,7,8),angle(4,3,7),angle(8,7,3)],1)
    return np.column_stack([distances,np.exp(-4*distances),angles])


def score(points,settings):
    x=features(points)
    if settings["method"]=="distance":
        return -x[:,0]
    if settings["method"]=="trees":
        p=np.asarray(points).reshape(-1,21,2)
        scale=np.maximum(np.linalg.norm(p[:,0]-p[:,9],axis=1),np.linalg.norm(p[:,5]-p[:,17],axis=1)).clip(1)
        extras=[np.linalg.norm(p[:,i]-p[:,j],axis=1)/scale for i in (4,8,12,16,20) for j in (0,2,5,9,13,17)]
        x=np.column_stack([x,*extras])
        raw=np.full(len(x),float(settings["bias"]))
        if len(x)==1:
            for tree in settings["trees"]:
                i=0
                while tree[i][0]>=0:
                    left,right,feature,cut,_=tree[i]
                    i=int(left if x[0,int(feature)]<=cut else right)
                raw[0]+=tree[i][4]
            return np.where(x[:,0]<=.60,raw,-1000.)
        for tree in settings["trees"]:
            nodes=np.asarray(tree)
            ix=np.zeros(len(x),int)
            for _ in range(3):
                left,right,feature,cut,_=nodes[ix].T
                go_left=x[np.arange(len(x)),np.maximum(feature,0).astype(int)]<=cut
                ix=np.where(left<0,ix,np.where(go_left,left,right)).astype(int)
            raw+=nodes[ix,4]
        return np.where(x[:,0]<=.60,raw,-1000.)
    z=(x-settings["mean"])/settings["scale"]
    raw=z @ np.asarray(settings["coef"])+settings["bias"]
    return np.where(x[:,0]<=.60,raw,-1000.)


