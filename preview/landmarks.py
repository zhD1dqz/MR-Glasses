import cv2
import numpy as np

def scale(p):
    return max(1., np.linalg.norm(p[0]-p[9]), np.linalg.norm(p[5]-p[17]))


def upright_affine(points, size_px=128):
    base = points[[5,9,13,17]].mean(0)
    axis = base - points[0]
    axis /= max(np.linalg.norm(axis), 1e-4)
    size = scale(points)
    center = base + .12*size*axis
    rot = np.float32([[-axis[1],axis[0]],[-axis[0],-axis[1]]])*size_px/(3.4*size)
    return np.column_stack([rot,size_px/2-rot@center])


def draw(image,p):
    xy = p.round().astype("int32")
    for chain in [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]]:
        cv2.polylines(image,[xy[chain]],False,(30,230,80),1,cv2.LINE_AA)
    for i,pt in enumerate(xy):
        cv2.circle(image,pt,4 if i in (4,8) else 2,(0,50,255) if i==4 else (255,180,0),-1)
