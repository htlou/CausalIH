"""Optional additional hidden layers after the PCA-to-hidden map."""
import torch
from torch import nn
import torch.nn.functional as F

class Extra(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.res=a.res
        self.gate=a.gate
        self.hidden=nn.Linear(a.width,a.expand)
        self.post=a.post
        if self.gate:
            self.factor=nn.Linear(a.width,a.expand)
        if self.res:
            self.out=nn.Linear(a.expand,a.width)
        self.outwidth=a.width if self.res else a.expand
    def forward(self,x):
        h=F.silu(self.hidden(x))
        if self.gate:h=h*self.factor(x)
        if self.res:h=x+self.out(h)
        if self.post:h=F.layer_norm(h,(h.shape[-1],))
        return h
    def ops(self,params,prefix):
        from fit import make_linear
        gate=make_linear(self.hidden,prefix+'hidden',params)
        if self.gate:
            up=make_linear(self.factor,prefix+'up',params)
            body=[dict(op='glu',gate=gate,up=up,fn='silu')]
        else:
            body=[gate,dict(op='act',fn='silu')]
        if self.res:
            body.append(make_linear(self.out,prefix+'down',params))
            body=[dict(op='residual',body=body)]
        if self.post:body.append(dict(op='layernorm',eps=1e-5))
        return body
