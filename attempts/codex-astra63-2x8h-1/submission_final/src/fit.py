"""Optimize cross-world interchange in cached discovery data."""
import argparse,json,os,sys,math,time,copy,gc
import torch, numpy as np
from design import Design,evaluate,short,training_indices
from features import Feature,Features,run,Curve,Projection,Dictionary
from tail import bounds,Tail,CudaCall,start_layer
import torch.nn.functional as F

def metrics(p,lp,t,n,ctl,reg,klw=0.):
    tv=.5*(p-t).abs().sum(1)
    kl=(t*(t.clamp_min(1.e-8).log()-lp)).sum(1).clamp_min(0.)
    loss0=(kl+.04).sqrt()-.2
    loss=(1-ctl)*(loss0*(1-klw)+kl*.5*klw) + ctl*tv
    loss=loss.mean()+reg*F.relu(n-1.).square().mean()
    return loss,torch.stack((loss.detach(),tv.mean().detach(),kl.mean().detach(),n.mean().detach(),(n>1).float().mean()))

def make_calls(tail,fts,a):
    first=[]
    if getattr(a,'post',0):
        assert a.aux and len(fts.sites)>1 and set(fts.sites[0].group.cpu().tolist())=={0,1,2}
    if getattr(a,'each',False):
        seen=set()
        for s in fts.sites:
            for j,i in enumerate(s.group.cpu().tolist()):
                if i not in seen:
                    first.append((s,j,i))
                    seen.add(i)
    def backward(h,cs,kv,adj,opt,donors,mask,t,ctl,labels,same,ht,alt):
        fts.zero_grad(set_to_none=True)
        p,lp,n=run(tail,fts,h,cs,kv,adj,opt,donors,mask)
        loss,stat=metrics(p,lp,t,n,ctl,a.reg,a.klw)
        if getattr(a,'corners',None):
            from quartets import penalty
            loss=loss+a.corners*penalty(p,t)
        if getattr(a,'twins',0)>0:
            count=a.bs//4
            error=(p[:count]-p[-count:])-(t[:count]-t[-count:])
            loss=loss+.5*a.twins*((error.square()+.0004).sqrt()-.02).sum(1).mean()
        if a.aux:
            site=fts.sites[0]
            k=site.k if a.allaux else min(site.k,3)
            if first:
                z=torch.stack([s.logits[:,j] for s,j,i in first],1)
                target=torch.stack([labels[:,i] for s,j,i in first],1)
            else:
                z=site.logits[:,:k]
                target=labels[:,site.group[:k]]
            errors=F.softplus(-z*target*2.)+.02*(z*target)
            if getattr(a,'recipient',1.)!=1. or getattr(a,'perm',1.)!=1.:
                assert not first and not a.allaux
                weight=torch.where(site.group[:k]==0,1.,a.perm)
                u,v=(errors*weight).chunk(2)
                anchor=(a.recipient*u.mean()+v.mean())/(1.+a.recipient)
            else:
                anchor=errors.mean()
            loss=loss+a.aux*anchor
        if a.contrast:
            site=fts.sites[0]
            k=min(site.k,12)
            z=site.logits[:,3:k]
            # Configs with contrast supervision have H,A,B repeating.
            aux=F.smooth_l1_loss(z,labels[:,3:k],beta=.5)
            loss=loss+a.contrast*aux
        if getattr(a,'post',0):
            # Expect the true post-swap bit on the edited trajectory, and
            # the unmodified donor value on the clean donor trajectory.
            for site in fts.sites[1:]:
                k=min(site.k,3)
                target=labels[:,-3:][:,site.group[:k]]
                u=site.logits[:,:k]*target
                loss=loss+a.post*(F.softplus(-2.*u)+.02*u).mean()/(len(fts.sites)-1)
        if a.regsame:
            loss=loss+a.regsame*(n.square()*same[:,None]).mean()
        if a.align:
            site=fts.sites[0]
            delta=site.shift/site.B
            gt=(ht.float()-h.float())/site.B
            cost=(delta-gt).square().sum(-1)/(.25+gt.square().sum(-1))
            loss=loss+a.align*cost.mean()
        if getattr(a,'angle',0):
            # Encourage alignment of the first edit with the natural effect,
            # avoiding a norm target. Soft floor controls the gradient for
            # near-zero edits and near-identical counterfactuals.
            site=fts.sites[0]
            delta=site.shift/site.B
            gt=(ht.float()-h.float())/site.B
            length=(delta.square().sum(1)+.01).sqrt()*(gt.square().sum(1)+.01).sqrt()
            loss=loss-a.angle*((delta*gt).sum(1)/length).mean()
        if getattr(a,'trajectory',0):
            # Match the total residual displacement from the clean state
            # after each write. Later sites include propagated earlier edits.
            terms=[]
            for i,site in enumerate(fts.sites):
                clean,cf=ht[:,:,i].float().unbind(1)
                delta=(site.edited-clean)/site.B
                gt=(cf-clean)/site.B
                scale=(delta.square().sum(1)+.01).sqrt()*(gt.square().sum(1)+.01).sqrt()
                terms.append(((delta*gt).sum(1)/scale).mean())
            loss=loss-a.trajectory*torch.stack(terms).mean()
        if getattr(a,'factor',0):
            # The two action prompts agree on every swapped bit. Only
            # penalize the group contribution for those bits.
            penalties=[]
            for i,c in enumerate(fts.sites):
                dif=c.delta(donors[:,i].float(),alt[:,i].float(),mask)/c.B
                penalties.append(dif.square().sum(1).mean())
            loss=loss+a.factor*torch.stack(penalties).mean()
        loss.backward()
        return stat
    @torch.no_grad()
    def pred(h,cs,kv,adj,opt,donors,mask,t):
        return run(tail,fts,h,cs,kv,adj,opt,donors,mask)[0]
    return CudaCall(backward),CudaCall(pred)

def make_fts(a,tr,filt=None):
    ls=a.ls;bs=bounds(a.model)
    ks=a.ks or [a.k//len(ls)+int(i<a.k%len(ls)) for i in range(len(ls))]
    groups=None
    if a.groups:groups=[[int(z) for z in g] for g in a.groups]
    cls=Projection if a.mode=='das' else Feature
    if a.curve>0:
        from functools import partial
        cls=partial(Curve,width=a.curve)
    if a.dictionary:
        from functools import partial
        cls=partial(Dictionary,width=a.curve or 12,rank=a.dictionary)
    hx=tr.h if filt is None else tr.h[filt.repeat_interleave(32)]
    fts=Features(ls,[cls(hx[:,i],bs[L],ki,a.hid,a.mode,None if groups is None else groups[i]) for i,(L,ki) in enumerate(zip(ls,ks))])
    if getattr(a,'shared',False):
        assert a.hid
        for site in fts.sites:
            site.shared=True
            site.W=fts.sites[0].W
            if hasattr(site,'transform'):site.transform=fts.sites[0].transform
            if hasattr(site,'basis'):
                site.basis=fts.sites[0].basis
                site.shrink=fts.sites[0].shrink
            if a.dictionary:site.D=fts.sites[0].D
    return fts

def fit(a,train,dev,tail,tr,dv):
    t0=time.time()
    torch.manual_seed(a.seed)
    from holdout import mask as worldmask
    filt=worldmask(a.holdout,len(train.p)//32) if a.holdout else None
    fts=make_fts(a,tr,filt).cuda()
    print('train',a,'nparams',sum(p.numel() for p in fts.parameters()),flush=True)
    if getattr(a,'warm',0):
        from warm import initialize
        assert filt is None and a.n==16 and a.aug>=16
        initialize(fts.sites[0],tr.h[:,0],a.warm,tie=a.tie)
        torch.cuda.empty_cache()
    for site in fts.sites:
        site.drop=a.drop
    opt=torch.optim.AdamW(fts.params(a.lr,a.dlr,a.vlr),betas=(.9,.98),weight_decay=.03,fused=True)
    lrs=[g['lr'] for g in opt.param_groups]
    if a.load:fts.load_state_dict(torch.load(a.load,map_location='cuda',weights_only=True))
    bw,ev=make_calls(tail,fts,a)
    if getattr(a,'drawseed',None) is not None:
        torch.manual_seed(a.drawseed)
    inds=training_indices(train.p,a.steps*a.bs,a.control,a.macro,filt,a.matched,a.mixed,getattr(a,'singles',False),
                          getattr(a,'primary',1.),getattr(a,'singlewt',1.))
    if getattr(a,'corners',None) is not None:
        assert a.n==16 and filt is None and not a.twins and not a.singles
        from quartets import replace
        inds=replace(inds,train.p,a.bs)
    if getattr(a,'twins',0):
        from design import pair_donors
        inds=pair_donors(inds,train.p,a.bs)
    from probe import states
    tab=states()
    if getattr(a,'factor',0):
        # Pair the donor with an otherwise identical prompt that changes a
        # variable outside the intervention set, or with a new presentation.
        gen=torch.Generator().manual_seed(5012+a.seed)
        _,dd,mask,_=inds
        other=(torch.rand(mask.size(),generator=gen)-mask).argmax(1)
        alts=dd^(torch.tensor([16,8,4])[other])
        if a.view:
            assert a.n==16 and a.aug and a.aug%16==0 and filt is None
            select=torch.rand(len(dd),generator=gen)<a.view
            view=(dd//65536+torch.randint(1,a.aug//16+1,(len(dd),),generator=gen))%(1+a.aug//16)
            alts=torch.where(select,view*65536+dd%65536,alts)
    if a.contrast:
        from design import contrast_targets
        contrasts=contrast_targets(train.p)
    ema=[p.detach().clone() for p in fts.parameters()]
    stats=[];path=f'results/{a.name}/{a.model}/k{a.k}'
    os.makedirs(path,exist_ok=True)
    for it in range(1,a.steps+1):
        r=(it-1)/a.steps
        eta=min((it+5)/25.,.1+.9*math.cos(math.pi*.5*r)**2)
        for g,lr in zip(opt.param_groups,lrs):g['lr']=lr*eta
        ctl=a.tvloss*min(1.,max(0.,(r-.15)*2.))
        idx=[x[(it-1)*a.bs:it*a.bs] for x in inds]
        rr,dd,mask,tt=idx
        batch=tr.batch(*idx)
        labs=tab[torch.cat([rr,dd])//4%8] if a.aux or a.contrast else mask
        if a.contrast:
            labs=torch.cat([labs,contrasts[torch.cat([rr,dd])]],1)
        if getattr(a,'post',0):
            labs=torch.cat([labs,tab[torch.cat([tt,dd])//4%8]],1)
        ht=tr.h[tt,0] if a.align or getattr(a,'angle',0) else mask
        if getattr(a,'trajectory',0):
            assert not (a.angle or a.align)
            ht=torch.stack([tr.h[rr],tr.h[tt]],1)
        alt=tr.h[alts[(it-1)*a.bs:it*a.bs]] if getattr(a,'factor',0) else mask
        stat=bw(*batch,torch.tensor(ctl),labs,rr==tt,ht,alt)
        torch.nn.utils.clip_grad_norm_(fts.parameters(),.5)
        opt.step()
        if a.mode=='das':
            for c in fts.sites:c.retract()
        with torch.no_grad():torch._foreach_lerp_(ema,[p.detach() for p in fts.parameters()],max(.06,1./it))
        stats.append(stat.clone())
        if it==1 or it%a.log==0 or it==a.steps:
            means=torch.stack(stats).mean(0).tolist();stats=[]
            print(time.ctime(),'%d/%d %.1fs'%(it,a.steps,time.time()-t0),'loss/tv/kl/n/clip',*['%.3f'%x for x in means],'gpu %.1f'%(torch.cuda.max_memory_allocated()/1e9))
            if not math.isfinite(means[0]):raise RuntimeError('diverged')
        if it in a.val or it==a.steps:
            with torch.no_grad():
                old=[p.detach().clone() for p in fts.parameters()]
                torch._foreach_copy_(list(fts.parameters()),ema)
                if a.mode=='das':
                    for c in fts.sites:c.retract()
                pref=path+('/step%d'%it if it!=a.steps else '')
                os.makedirs(pref,exist_ok=True)
                torch.save(fts.state_dict(),pref+'/params.pt')
                json.dump(vars(a),open(pref+'/config.json','w'),indent=2)
                fts.export(pref,a.model,a.k,a.name+' | discovery factorial design with cross-world donors | '+a.mode)
                sc,p=evaluate(dv,ev,a.evalbs)
                print('dev',it,short(sc),time.ctime(),flush=True)
                print('cells',' '.join(k+':%.2f'%v['F'] for k,v in sc['cells'].items()))
                np.save(pref+'/p.npy',p.numpy())
                json.dump(sc,open(pref+'/dev.json','w'),indent=2)
                torch._foreach_copy_(list(fts.parameters()),old)
    return sc

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('name')
    p.add_argument('--ls',nargs='+',type=int,required=True);p.add_argument('--k',type=int,default=16)
    p.add_argument('--ks',nargs='+',type=int)
    p.add_argument('--curve',type=int,default=0)
    p.add_argument('--dictionary',type=int,default=0)
    p.add_argument('--drop',type=float,default=0.)
    p.add_argument('--groups',nargs='+')
    p.add_argument('--hid',type=int,default=0);p.add_argument('--mode',default='linear')
    p.add_argument('--n',type=int,default=4);p.add_argument('--bs',type=int,default=128)
    p.add_argument('--steps',type=int,default=400);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--drawseed',type=int,default=None)
    p.add_argument('--val',nargs='*',type=int,default=[]);p.add_argument('--log',type=int,default=50)
    p.add_argument('--evalbs',type=int,default=256)
    p.add_argument('--lr',type=float,default=.0007);p.add_argument('--dlr',type=float,default=.02)
    p.add_argument('--vlr',type=float,default=.005);p.add_argument('--reg',type=float,default=.05)
    p.add_argument('--macro',type=float,default=.75);p.add_argument('--control',type=float,default=.27)
    p.add_argument('--tvloss',type=float,default=.75)
    p.add_argument('--cache',default='cpu');p.add_argument('--load',default=None)
    p.add_argument('--holdout',default='')
    p.add_argument('--aug',type=int,default=0)
    p.add_argument('--matched',type=float,default=0.)
    p.add_argument('--mixed',type=float,default=0.)
    p.add_argument('--aux',type=float,default=0.)
    p.add_argument('--recipient',type=float,default=1.)
    p.add_argument('--perm',type=float,default=1.)
    p.add_argument('--contrast',type=float,default=0.)
    p.add_argument('--allaux',action='store_true')
    p.add_argument('--shared',action='store_true')
    p.add_argument('--each',action='store_true')
    p.add_argument('--singles',action='store_true')
    p.add_argument('--singlewt',type=float,default=1.)
    p.add_argument('--primary',type=float,default=1.)
    p.add_argument('--warm',type=int,default=0)
    p.add_argument('--tie',type=float,default=.15)
    p.add_argument('--post',type=float,default=0.)
    p.add_argument('--factor',type=float,default=0.)
    p.add_argument('--view',type=float,default=0.)
    p.add_argument('--twins',type=float,default=0.)
    p.add_argument('--corners',type=float,default=None)
    p.add_argument('--align',type=float,default=0.)
    p.add_argument('--angle',type=float,default=0.)
    p.add_argument('--trajectory',type=float,default=0.)
    p.add_argument('--klw',type=float,default=0.)
    p.add_argument('--regsame',type=float,default=0.)
    return p
def main():
    a=parser().parse_args();torch.set_num_threads(6);m=a.model
    print(time.ctime(),torch.cuda.mem_get_info())
    train=Design(m,a.n,aug=a.aug);dev=Design(m,0)
    sub=train.subset()
    print('subset',len(sub))
    tail=Tail(m,min(a.ls),sub)
    print('tail',time.ctime())
    tr=train.batcher(a.ls,fastkv=True,device=a.cache)
    dv=dev.batcher(a.ls,fastkv=True,device=a.cache)
    print('data',time.ctime())
    fit(a,train,dev,tail,tr,dv)
if __name__=='__main__':main()
