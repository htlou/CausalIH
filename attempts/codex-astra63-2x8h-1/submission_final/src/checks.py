"""Independent diagnostics from saved codecs, using the public codec runtime
and cached development suffix. The exact evaluation remains causalih.local_eval.
"""
import os,sys,time,json,random,pickle
import torch
import torch.nn.functional as F
import numpy as np
from causalih.validate import load_and_validate
from causalih.evaluate import resolve_plans,score_artifact
from causalih.scm import VARIABLES
from causalih.models import load_lock,model_info,load_model,make_builder
from causalih.data import load_worlds
from causalih.render import Codebook
from causalih.intervene import capture,collate
from prepare import cases
from tail import Tail,CudaCall,read
from design import Design,short

@torch.no_grad()
def targets(m,bs=32):
    cs=cases(m)
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    info=model_info(load_lock(),m)
    builder=make_builder(info)
    model=load_model(info)
    def target(c):
        r=c['recipient']
        return builder.build(worlds[r['world_id']],c['target_sid'],r['readout'],Codebook.from_json(r['codebook']))
    ids=[i for i,c in enumerate(cs) if c['label']=='change']
    ps=[target(cs[i]) for i in ids]
    L=info['n_layers']
    acts=torch.zeros(len(ps),L,4096,dtype=torch.bfloat16)
    order=sorted(range(len(ps)),key=lambda i:-len(ps[i]))
    locs=[(l,'decision') for l in range(L)]
    for j in range(0,len(ps),bs):
        idx=order[j:j+bs]
        b=collate([ps[i] for i in idx],builder.tok.pad_token_id,'cuda')
        h=capture(model,b,locs)
        acts[idx]=torch.stack([h[k] for k in locs],1).bfloat16().cpu()
        if j%(bs*10)==0:print(time.ctime(),m,j,len(ps))
    torch.save((torch.tensor(ids),acts),'cache/'+m+'/targets.pt')

def plan(m,dr):
    k=json.load(open(dr+'/manifest.json'))['budget']
    if k in (4,16,64,256):
        man,t,_=load_and_validate(dr,model_info(load_lock(),m),m,k)
    else:
        from combine import read_model
        man,t=read_model(dr)
    norm=json.load(open('/task/bounds/'+m+'.json'))['bounds']
    plans,gmap=resolve_plans(man,t,norm,'cuda')
    data={}
    for p in plans:
        assert p.position=='decision'
        G=torch.zeros(3,p.codec.latent_dim)
        for j,g in enumerate(VARIABLES):G[j,gmap.get(g,{}).get(p.name,[])]=1.
        data[p.layer]=p,G.cuda()
    return data

@torch.no_grad()
def checks(d,tail,kv,site,bs,targets,shuffle=False,skip=None,gains=None,extra=None,prototypes=None,clean_read=False):
    ls=sorted(site);L=ls[0]
    rr,dd,mask,_=d.indices
    if shuffle:
        gen=torch.Generator().manual_seed(312)
        dd=dd[torch.randperm(len(dd),generator=gen)]
    H=torch.stack([d.h(l) for l in ls],1).cuda()
    if extra is not None:H=torch.cat([H,extra.to(H.device)])
    cs=d.cs.cuda();opt=d.opt.cuda();adj=d.adj.cuda()
    def call(r,don,m):
        deltas=[]
        def edit(i,h):
            if i not in site:return h
            p,g=site[i];c=p.codec
            if i==skip:return h
            a=h.float();other=H[don,ls.index(i)].float()
            # In the clean_read diagnostic keep injecting into a, but
            # compute the subtraction from an unedited, separately run state.
            source=H[r,ls.index(i)].float() if clean_read and i>L else a
            zr=c.encode(source);zd=c.encode(other)
            sel=(m@g)>0
            if prototypes is None:
                dx=c.decode(torch.where(sel,zd,zr))-c.decode(zr)
            else:
                # A diagnostic replacement for the donor part only. Since
                # each decoder block is separable by variable, zeroing the
                # swapped groups removes them up to an additive constant.
                values,choice,replace_recipient=prototypes[i]
                avg,axis=values
                if replace_recipient:
                    dx=(m*(choice[don]-choice[r]))@axis
                else:
                    control=c.decode(torch.where(sel,0.,zr))-c.decode(zr)
                    dx=control+m@avg+(m*choice[don])@axis
            if gains is not None:dx=dx*gains[ls.index(i)]
            dx=dx*(p.bound/(dx.norm(dim=1,keepdim=True)+1.e-6)).clamp_max(1.)
            if with_deltas:
                # Keep both the bounded write itself and the cumulative
                # change through this point, relative to the clean input.
                total=(a+dx)-H[r,ls.index(i)].float()
                deltas.append(torch.stack([dx,total],1))
            return (a+dx).to(h.dtype)
        pred=tail(L,H[r,0],cs[r],kv[r,L-tail.L:],adj[r,L-d.L0:],opt[r],edit)[0]
        return pred,torch.stack(deltas,1) if deltas else pred
    fn=call if any('decoder_blocks' in p.codec.spec for p,_ in site.values()) else CudaCall(call)
    N=len(rr);pred=torch.empty(N,4)
    with_deltas=(not shuffle and targets is not None and skip is None)
    if with_deltas:delta=torch.empty(N,len(ls),2,4096,dtype=torch.bfloat16)
    assert N%bs==0
    for start in range(0,N,bs):
        sl=slice(start,start+bs)
        p,dx=fn(rr[sl].cuda(),dd[sl].cuda(),mask[sl].cuda())
        pred[sl]=p.cpu()
        if with_deltas:delta[sl]=dx.bfloat16().cpu()
    sc=score_artifact(d.cases,pred.numpy())
    if with_deltas:
        ids,ht=targets
        sc['alignment']={}
        for j,l in enumerate(ls):
            nat=ht[:,l].float()-H[rr[ids],j].float().cpu()
            actual,total=delta[ids,j].float().unbind(1)
            valid=nat.norm(dim=1)>0
            sim=F.cosine_similarity(nat,actual)
            rat=actual.norm(dim=1)/nat.norm(dim=1).clamp_min(1.e-5)
            cum=F.cosine_similarity(nat,total)
            relative=total.norm(dim=1)/nat.norm(dim=1).clamp_min(1.e-5)
            sc['alignment'][l]={'cos':float(sim[valid].mean()),'norm_ratio_mean':float(rat[valid].mean()),
                'cum_cos':float(cum[valid].mean()),'cum_ratio':float(relative[valid].mean()),
                'norm_ratio_median':float(rat[valid].median()),'n':int(valid.sum())}
    return sc,pred

def check_all(m,root,out,ablate=True):
    drs=[root+'/artifacts/'+m+'/k'+str(k) for k in (4,16,64,256)]
    all_plans=[plan(m,dr) for dr in drs]
    L=min(min(s) for s in all_plans)
    tail=Tail(m,L)
    dev=Design(m,0)
    kv=dev.kvs[0][:,L-dev.L0:].cuda()
    tt=read(m,'targets') if os.path.exists('cache/'+m+'/targets.pt') else None
    for dr,s in zip(drs,all_plans):
        res={}
        for name in ['main','shuffle']+(['omit'+str(l) for l in sorted(s)] if len(s)>1 and ablate else []):
            y,p=checks(dev,tail,kv,s,256,tt,name=='shuffle',int(name[4:]) if name.startswith('omit') else None)
            print(time.ctime(),dr,name,short(y),y.get('alignment'))
            res[name]=y
            np.save(out+'_'+os.path.basename(dr)+'_'+name+'.npy',p.numpy())
        json.dump(res,open(out+'_'+os.path.basename(dr)+'.json','w'),indent=1)
if __name__=='__main__':
    torch.set_num_threads(6)
    if sys.argv[1]=='targets':targets(sys.argv[2],int(sys.argv[3]))
    else:check_all(*sys.argv[1:])
