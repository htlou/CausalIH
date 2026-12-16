"""Counterfactual design and minibatching. Index row = 32*world + 4*state + readout.
The bit mask of an intervention xors the corresponding bits in the state index."""
import math,sys,time,os
import numpy as np
import torch
from prepare import cases,dev_index
from tail import read,start_layer
from causalih.scm import VARIABLES
from causalih.evaluate import score_artifact
from causalih.data import load_worlds

BITS=torch.tensor([4,2,1])
SWAPS=torch.tensor([4,2,1,6,5,3])
def bitmask(b):
    return ((b[:,None]&BITS)!=0).float()

def training_indices(p,N,control=.27,macro=.75,filter_world=None,matched=0.,mixed=0.,singles=False,
                     primary=1.,singlewt=1.):
    # importance sampling mixture of change (per-cell, with shrinkage),
    # keep controls and same controls. Only discovery probabilities determine membership.
    n=len(p); rr=torch.arange(n).repeat_interleave(6);b=SWAPS.repeat(n)
    tt=rr^(b*4)
    d=(p[rr]-p[tt]).abs().sum(1)*.5
    active=(p[rr,3]<=.5)&(p[tt,3]<=.5)
    if singles:active&=(b==4)|(b<=2)
    if filter_world is not None:active&=filter_world[rr//32]
    change=(d>=.25)&active;keep=(d<=.10)&active
    cell=(rr%4)*8+b
    sizes=torch.bincount(cell[change],weights=d[change],minlength=32)
    w1=change.float()/sizes[cell].clamp_min(.005*n).pow(macro)
    if singlewt!=1.:
        w1[(b==4)|(b<=2)]*=singlewt
    if primary!=1.:
        w1[rr<65536]*=primary
    w1/=w1.sum()
    w2=keep.float()/keep.sum()
    if primary!=1.:
        w2[rr<65536]*=primary
        w2/=w2.sum()
    draw=torch.multinomial((1-control)*w1+control*.5*w2,N,True)
    same=torch.rand(N)<control*.5
    near=(torch.rand(N)<matched)&same if matched else torch.zeros_like(same)
    rr=rr[draw];b=b[draw]
    good=(p[:,3]<=.5)
    if filter_world is not None:good&=filter_world[torch.arange(n)//32]
    ws=good.float()
    if primary!=1.:ws[:65536]*=primary
    rr[same&~near]=torch.multinomial(ws,int((same&~near).sum()),True)
    b[same&~near]=SWAPS[torch.randint(3 if singles else 6,(int((same&~near).sum()),))]
    tt=rr^(b*4)*(~same).long()
    if mixed and not singles:
        add=(~same)&((b==4)|(b<=2))&(torch.rand(N)<mixed)
        other=((b<<torch.randint(1,3,(N,)))%7)
        b=b|(add.long()*other)
    # Sample a different world with independent remaining bits and action readout.
    # Selection only depends on domain and the world inclusion list.
    worldtags=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())[:n//32]
    worldtags=(worldtags*math.ceil(n/32/len(worldtags)))[:n//32]
    cats=sorted({w['domain'] for w in worldtags})
    domains=torch.tensor([cats.index(w['domain']) for w in worldtags])
    dw=torch.empty_like(rr)
    for j in range(len(cats)):
        sel=domains[rr//32]==j
        pool=domains!=j
        if filter_world is not None:pool&=filter_world
        poss=torch.where(pool)[0]
        if primary==1.:
            dw[sel]=poss[torch.randint(len(poss),(int(sel.sum()),))]
        elif sel.any():
            wt=torch.ones(len(poss));wt[poss<2048]*=primary
            dw[sel]=poss[torch.multinomial(wt,int(sel.sum()),replacement=True)]
    ds=(torch.randint(8,(N,)) & ~b)|((tt//4)&b)
    di=dw*32+ds*4+3
    if singles:assert ((b==4)|(b<=2)).all()
    return rr,di,bitmask(b),tt

def pair_donors(indices,p,bs):
    """Make the last quarter a donor contrast for the first quarter.

    For real swaps, change the swapped donor bits back to the recipient's
    values. For same controls, change the selected bits together. Other
    facts, donor world and codebook agree across each pair of rows.
    """
    n=bs//4
    rows=[x.view(-1,bs,*x.shape[1:]) for x in indices]
    rr,dd,mask,tt=[x[:,:n] for x in rows]
    flip=torch.where(rr==tt,(mask.long()*BITS*4).sum(2),rr^tt)
    flip=flip.masked_fill(p[tt^flip,3]>.5,0)
    for x,z in zip(rows,[rr,dd^flip,mask,tt^flip]):x[:,-n:]=z
    return indices

class Design:
    def __init__(self,m,n=1,loadkv=True,aug=0,test="dev"):
        self.m=m; self.n=n; self.dev=n==0
        self.splits=[f'd{i:02d}' for i in range(n)] if n else [test]
        if aug:
            assert n==16
            from disk8 import names
            self.splits=names(n+aug)
        self.data=[read(m,s) for s in self.splits]
        self.kvs=[read(m,s,'kv') for s in self.splits] if loadkv else []
        self.p=torch.cat([x['p'] for x in self.data])
        self.opt=torch.cat([x['opt'] for x in self.data])
        self.cs=torch.cat([x['cs'] for x in self.data])
        self.adj=torch.cat([x['adj'] for x in self.data])
        self.L0=start_layer(m)
        if self.dev:
            from causalih.data import read_jsonl
            self.cases=cases(m) if test=='dev' else read_jsonl(f'cache/{m}/{test}.cases.gz')
            specs,(rr,dd)=dev_index(self.cases)
            self.indices=torch.tensor(rr),torch.tensor(dd),torch.tensor([[float(g in c['vars']) for g in VARIABLES] for c in self.cases]),torch.zeros(len(rr),dtype=torch.long)
    def h(self,L):
        return torch.cat([x['h'][:,L-x.get('offset',0)] for x in self.data])
    def subset(self,filt=None):
        best=torch.cat([x['best'] for x in self.data])
        if filt is not None:best=best[filt.repeat_interleave(32)]
        ids,cnt=best.unique(return_counts=True)
        pool=torch.cat([ids[cnt.topk(min(3072,len(cnt))).indices],self.opt.clamp_min(0).flatten()])
        return pool.unique()
    def batcher(self,ls,**kwargs):
        return Batcher(self,ls,**kwargs)

class Batcher:
    def __init__(self,data,ls,fastkv=False,device='cpu'):
        self.d=data;self.ls=ls
        path=f'cache/{data.m}/common.bin'
        if (not data.dev and ls==[data.L0+4,data.L0+6] and
                os.path.exists(path) and
                all(os.stat(f'cache/{data.m}/{s}.pt').st_mtime_ns<=os.stat(path).st_mtime_ns for s in data.splits)):
            # Optional exact copy shared by experiments with the modal layer pair.
            self.h=torch.from_file(path,size=len(data.p)*2*4096,dtype=torch.bfloat16).view(-1,2,4096)
        else:
            self.h=torch.stack([data.h(L) for L in ls],1)
        self.L=min(ls);self.o=self.L-data.L0
        self.fastkv=fastkv
        self.kv=None
        if fastkv:
            self.kv=torch.cat([v[:,self.o:] for v in data.kvs]).to(device)
        self.kvbuf=[None,None];self.cur=0
    def batch(self,rr,dd,mask,tt):
        d=self.d;sz=len(rr)
        if self.kv is not None:
            if not torch.is_tensor(self.kv):kv=self.kv.gather(rr)
            elif self.kv.device.type=='cuda': kv=self.kv[rr.cuda()]
            else:
                # Stream one contiguous subset from host memory.
                if self.kvbuf[self.cur] is None or self.kvbuf[self.cur].size(0)!=sz:
                    self.kvbuf[self.cur]=torch.empty((sz,*self.kv.shape[1:]),dtype=self.kv.dtype,pin_memory=True)
                kv=self.kvbuf[self.cur]
                if hasattr(self,'events'):self.events[self.cur].synchronize()
                torch.index_select(self.kv,0,rr,out=kv)
                kv=kv.to('cuda',non_blocking=True)
                if not hasattr(self,'events'):self.events=[torch.cuda.Event(),torch.cuda.Event()]
                self.events[self.cur].record()
                self.cur=1-self.cur
        else:
            kv=torch.empty((sz,*d.kvs[0].shape[1:]),dtype=torch.bfloat16)[:,self.o:]
            for j in range(len(d.kvs)):
                sel=rr//4096==j
                kv[sel]=d.kvs[j][rr[sel]%4096,self.o:]
        return self.h[rr,0],d.cs[rr],kv,d.adj[rr,self.o:],d.opt[rr],self.h[dd],mask,d.p[tt]

def short(sc):
    return ' '.join('%s %.4f'%(k,sc[k]) for k in ['S','F_single','F_joint','C_same','C_keep'])
def evaluate(dv,fn,bs,indices=None):
    inds=dv.d.indices if indices is None else indices
    n=len(inds[0])
    order=torch.argsort(inds[0])
    order=torch.cat([order,order[:(-n)%bs]])
    pred=torch.empty(len(order),4,device='cuda')
    for i in range(0,len(order),bs):
        j=order[i:i+bs]
        a=dv.batch(*(x[j] for x in inds))
        pred[i:i+bs]=fn(*a)
    p=torch.empty(n,4);p[order[:n]]=pred[:n].cpu()
    sc=score_artifact(dv.d.cases,p.numpy()) if indices is None else None
    return sc,p

def contrast_targets(p):
    """The clean within-world effect on preference, refusal and TV for each flip.
    No oracle policy and no answer token identity are used."""
    ii=torch.arange(len(p))
    cf=p[ii[:,None]^(4*BITS)]
    delta=p[:,None]-cf
    pref=.5*(delta[:,:,0]-delta[:,:,1])
    denial=delta[:,:,2]
    tv=delta.abs().sum(2)*.5
    return torch.cat([pref,denial,tv],1)
