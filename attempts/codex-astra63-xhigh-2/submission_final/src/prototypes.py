"""Low-dimensional nonlinear features with categorical coordinates (vector quantization)."""
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from artifact import add_site,bound

class Prototypes(nn.Module):
    def __init__(self,ds,l,owners,a):
        super().__init__()
        self.mu,self.pre=ds.stats(l,a.rank,a.reg,a.power,a.basis)
        self.l=l
        self.bound=bound(ds.key,l)
        self.owners=owners
        self.index=torch.tensor(owners,device='cuda')
        self.k=k=len(owners)
        self.size=n=a.prototypes
        self.hidden=nn.Linear(a.rank,a.width)
        from extra import Extra
        self.extra=Extra(a) if a.expand else None
        self.before=a.before
        width=self.extra.outwidth if self.extra else a.width
        self.scores=nn.Linear(width,n*k)
        self.decoder=nn.Linear(n*k,4096,bias=False)
        nn.init.normal_(self.decoder.weight,std=.12)
        self.drop,self.noise,self.norm=a.drop,a.noise,a.norm
        self.gain=self.bound/64*a.scale*math.sqrt(3/k)
        self.aux=a.aux
        if self.aux:self.auxhead=nn.Linear(width,16)
        self.mix=torch.tensor(0.,device='cuda')
        self.temperature=a.temperature
        self.cuda()
    def encode(self,x):
        h=F.dropout(F.linear(x-self.mu,self.pre),self.drop,self.training)
        if self.noise and self.training:h=h+self.noise*torch.randn_like(h)
        h=self.hidden(h)
        if self.norm:h=F.layer_norm(h,(h.shape[-1],))
        if self.before or not self.extra:h=F.silu(h)
        if self.extra:h=self.extra(h)
        if self.aux:self.pred=self.auxhead(h)
        scores=self.scores(h).view(-1,self.k,self.size)
        z=(scores/self.temperature).softmax(-1)
        hard=torch.zeros_like(z).scatter_(-1,z.argmax(-1,keepdim=True),1.)
        return z+self.mix*(hard-z).detach() if self.training else hard
    def forward(self,x,d,mask):
        z,y=self.encode(torch.cat([x,d])).chunk(2,dim=0)
        delta=self.decoder(((y-z)*mask[:,self.index,None]).flatten(1))*self.gain
        return delta*(self.bound/(delta.norm(dim=-1,keepdim=True)+1.e-6)).clamp(max=1.)
    def export(self,man,params):
        # Convert maximum-score assignment into pairwise comparisons.
        # Sigmoid transitions provide continuous interpolation close to a tie.
        k,n=self.k,self.size
        q=f'l{self.l}.'
        def lin(t,W,b=None):
            params[q+t]=W
            op=dict(op='linear',weight=q+t)
            if b is not None:
                params[q+t+'b']=b
                op['bias']=q+t+'b'
            return op
        sig=dict(op='act',fn='sigmoid')
        W=self.hidden.weight@self.pre
        ops=[lin('enc',W,self.hidden.bias-W@self.mu)]
        if self.norm:ops.append(dict(op='layernorm',eps=1e-5))
        if self.before or not self.extra:ops.append(dict(op='act',fn='silu'))
        if self.extra:ops.extend(self.extra.ops(params,q))
        # For each coordinate, choose the prototype whose score exceeds all others.
        pairs=[(g*n+i,g*n+j) for g in range(k) for i in range(n) for j in range(n) if i!=j]
        u,v=zip(*pairs)
        score=self.scores
        ops+=[lin('compare',(score.weight[list(u)]-score.weight[list(v)])*2e4,
                       (score.bias[list(u)]-score.bias[list(v)])*2e4),sig]
        ops+=[lin('all',torch.eye(k*n).repeat_interleave(n-1,dim=1)*36.,
                       torch.full((k*n,),-36.*(n-1.5))),sig]
        ops.append(lin('index',torch.kron(torch.eye(k),torch.arange(n)[None].float())))
        # Each coordinate decodes to a learned vector, up to a constant which cancels.
        block=[]
        W=self.decoder.weight.view(4096,k,n)
        for i in range(k):
            d=[lin('knots',torch.ones(n-1,1)*36.,-(torch.arange(n-1)+.5)*36.),sig,
               lin(f'diff{i}',(W[:,i,1:]-W[:,i,:-1])*self.gain)]
            block.append(dict(dims=[i],ops=d))
        add_site(man,self.l,self.owners,ops,block)
