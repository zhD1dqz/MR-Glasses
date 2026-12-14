"""Small multiscale heatmap network for square hand crops."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.net=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))

    def forward(self,x):
        return F.relu(x+self.net(x))


class Student(nn.Module):
    def __init__(self, width32=24, width16=32, width8=48, width4=72, input_channels=3):
        super().__init__()
        self.s32=nn.Sequential(conv(input_channels,16,5,2),conv(16,width32,3,2),Block(width32))
        self.s16=nn.Sequential(conv(width32,width16,3,2),Block(width16))
        self.s8=nn.Sequential(conv(width16,width8,3,2),Block(width8),Block(width8))
        self.s4=nn.Sequential(conv(width8,width4,3,2),Block(width4),Block(width4))
        self.up8=conv(width4,width8,1)
        self.up16=conv(width8,width16,1)
        self.up32=conv(width16,width32,1)
        self.mix8=conv(width8,width8)
        self.mix16=conv(width16,width16)
        self.head=nn.Sequential(conv(width32,width32),nn.Conv2d(width32,21,1))

    @classmethod
    def from_state_dict(cls, state):
        model = cls(width32=len(state["s32.1.0.weight"]), width16=len(state["s16.0.0.weight"]),
                    width8=len(state["s8.0.0.weight"]), width4=len(state["s4.0.0.weight"]),
                    input_channels=state["s32.0.0.weight"].shape[1])
        model.load_state_dict(state)
        return model

    def forward(self,x):
        a=self.s32(x)
        b=self.s16(a)
        c=self.s8(b)
        d=self.s4(c)
        c=self.mix8(c+F.interpolate(self.up8(d),scale_factor=2,mode="nearest"))
        b=self.mix16(b+F.interpolate(self.up16(c),scale_factor=2,mode="nearest"))
        return self.head(a+F.interpolate(self.up32(b),scale_factor=2,mode="nearest"))


def decode(logits):
    prob=logits.float().flatten(2).softmax(-1).reshape_as(logits)
    height,width=logits.shape[-2:]
    x_axis=torch.arange(width,device=logits.device)
    y_axis=torch.arange(height,device=logits.device)
    peak=logits.flatten(2).argmax(2)
    px,py=peak%width,peak//width
    local=prob*((x_axis-px[...,None]).abs()<=3).unsqueeze(2)*((y_axis-py[...,None]).abs()<=3).unsqueeze(3)
    xy=torch.stack([(local.sum(2)*x_axis).sum(-1),(local.sum(3)*y_axis).sum(-1)],-1)
    return xy/local.sum((2,3)).clamp_min(1e-8).unsqueeze(-1)*4


class Deploy(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,x):
        return decode(self.model(x))
