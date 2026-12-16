"""Train causal feature models with cross-world interchange on a compressed replay of the transformer."""
import argparse,copy,math,gc,sys,time,os,json
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from extra import Extra
from cache import model_key,MODELS,prefix,timestr,start
from artifact import add_site,write,bound,new
from replay import Tail,Dev,table,brief,subset,getcache

class Data:
    def __init__(self,key,first,n=256,tag='disc',low=True,stream=False,last=None,early=None,thin=0,tail=None):
        assert n%32==0
        self.key=key
        self.first=first
        self.stream=stream
        self.early=early
        if early:
            from branch import spec
            self.early_cost=sum(c['latent_dim'] for c in spec(key,early)[0]['codecs'].values())
        else:self.early_cost=0
        self.tags=tag.split('+')
        self.n=n*len(self.tags)
        self.per=n
        self.last=last
        self.restrict(None)
        data={}
        print(timestr(),'reading',n,tag,first)
        blocks=[t+f'{i:04d}' for i in range(0,n,32) for t in self.tags]
        def load(name):
            d=getcache(key,name,first)
            if thin:
                from reducekv import reduce_cache
                d=reduce_cache(d,tail,thin)
            return d
        for j,b in enumerate(blocks):
            i=32*j
            part=load(b)
            if self.last is not None:part['h']=part['h'][:,:self.last-first+1]
            if low:part['kv']=part['kv'].to(torch.float8_e4m3fn).view(torch.uint8)
            if not data:
                double={'h','kv','co'} if early else set()
                data={k:torch.empty((self.n*(64 if k in double else 32),*v.shape[1:]),device=('cpu' if stream and k=='kv' else 'cuda'),dtype=v.dtype) for k,v in part.items()}
                if early:data['bit']=torch.empty(self.n*32,device='cuda')
            for k,v in part.items():data[k][i*32:(i+32)*32].copy_(v)
            del part
            if early:
                alt=load(early+'_'+b)
                if self.last is not None:alt['h']=alt['h'][:,:self.last-first+1]
                if low:alt['kv']=alt['kv'].to(torch.float8_e4m3fn).view(torch.uint8)
                for k in double:data[k][(self.n+i)*32:(self.n+i+32)*32].copy_(alt[k])
                data['bit'][i*32:(i+32)*32]=alt['bit']
                del alt
        self.data=data
        self.whiten={}
        print(timestr(),'done reading',round(torch.cuda.memory_allocated()/1e9,2),'GB')
    def restrict(self,world_indices):
        self.whiten={}
        self.indices=None
        if world_indices is not None:
            self.indices=torch.as_tensor(world_indices,dtype=torch.long,device='cuda').view(-1,1)
            self.indices=((self.indices//32*len(self.tags)+torch.arange(len(self.tags),device='cuda'))*32+self.indices%32).flatten().sort().values
            self.allowed=torch.zeros(self.n,device='cuda',dtype=torch.bool)
            self.allowed[self.indices]=True
            self.rows=(self.indices[:,None]*32+torch.arange(32,device='cuda')).flatten()
    def stats(self,l,rank=768,reg=.02,power=.45,basis="pca"):
        k=(l,rank,reg,power,basis)
        if k not in self.whiten:
            pick=self.rows[:32768] if self.indices is not None else slice(None,32768)
            x=self.data['h'][pick,l-self.first].float()
            mean=x.mean(0)
            x=x-mean
            c=x.T@x/len(x)
            if basis=='pca':
                # Leading principal components with damped whitening
                eig,U=torch.linalg.eigh(c)
                eig=eig[-rank:].flip(0).clamp(min=0)
                W=U[:,-rank:].flip(1).T.contiguous() * ((eig+eig.mean()*reg)**(-power))[:,None]
            else:
                # Select axes that are especially sensitive to the three interventions,
                # using variability within a world-readout pair across the eight states.
                if basis=='diff':
                    dx=x.reshape(-1,8,x.shape[1])
                    dx=(dx-dx.mean(1,keepdim=True)).flatten(0,1)
                    eig,U=torch.linalg.eigh(dx.T@dx/len(x))
                    U=U[:,-rank:].flip(1).T.contiguous()
                    var=(x@U.T).square().mean(0)
                    W=U*(var+var.mean()*reg).pow(-power)[:,None]
                elif basis in ('fisher','blend'):
                    d=min(2048,4096)
                    eig,U=torch.linalg.eigh(c)
                    e=eig[-d:].flip(0).clamp(min=0)
                    V=U[:,-d:].flip(1).T.contiguous()
                    B=V*(e+e.mean()*reg).pow(-.5)[:,None]
                    dx=(x@B.T).reshape(-1,8,d)
                    dx=(dx-dx.mean(1,keepdim=True)).flatten(0,1)
                    _,V2=torch.linalg.eigh(dx.T@dx/len(x))
                    keep=rank if basis=='fisher' else rank//2
                    P=V2[:,-keep:].flip(1).T@B
                    if basis=='blend':
                        P=torch.cat([P,B[:rank-keep]],0)
                    mag=P.norm(dim=-1).clamp_min(1e-6).pow(2*power-1.)
                    W=P*mag[:,None]
                else:raise ValueError(basis)
            W=W/((x[:4096]@W.T).square().mean().sqrt())
            self.whiten[k]=mean,W
        return self.whiten[k]
    def sampling(self,a):
        # sample all directed edges and pairwise diagonals of each counterfactual cube
        m=self.n*32
        ix=torch.arange(m*6,device='cuda')
        rec=ix//6
        var=ix%6+1
        p0=self.data['p'][rec]
        ps=self.data['p'][rec^var]
        mag=(p0-ps).abs().sum(-1)/2
        valid0=p0[:,3]<=.5
        if self.indices is not None:valid0&=self.allowed[rec//32]
        if a.no_honly:valid0&=var!=4
        if a.single:valid0&=(var&(var-1))==0
        if a.joint:valid0&=(var&(var-1))!=0
        valid=valid0&(ps[:,3]<=.5)
        changed=((mag>=.25)&valid).float()
        keep=((mag<=.10)&valid).float()
        sid=rec//8%4
        cell=(var-1)*4+sid
        mass=torch.zeros(24,device='cuda').scatter_add_(0,cell,changed*(mag**a.tvweight))
        weight=changed/mass[cell].clamp(min=mass.max()*a.floor).pow(a.balance)
        if a.down and model_key(a.model)==MODELS[1]:
            # tiny cells, often below the official minimum count on a 512 world split
            weight=torch.where((sid==0)&(var<4),weight*(1.-a.down),weight)
        if a.single_weight!=1.:
            weight=torch.where((var&(var-1))==0,weight*a.single_weight,weight)
        if a.axis>0:
            # Optional extra emphasis on directly implicated cells
            weight*=1+a.axis*(((var&(4>>sid))!=0)|(sid==3)).float()
        seq=(rec//1024)%len(self.tags)
        def unit(x):
            if len(self.tags)>1 and a.origin>0.:
                part=x*(seq==0)
                rest=x*(seq>0)
                return (a.origin*part/part.sum()+(1-a.origin)*rest/rest.sum())
            return x/x.sum()
        probs=torch.cat([unit(weight)*(1-a.keep-a.same)+a.keep*unit(keep),a.same*((1.-a.hard)*unit(valid0.float())+a.hard*unit(weight))])
        picks=torch.multinomial(probs,a.steps*a.bs,replacement=True).view(a.steps,a.bs)
        same=picks>=m*6
        picks=picks%(m*6)
        rid=picks//6
        var=picks%6+1
        tgt=rid^(var*(~same).long())
        if a.partial:
            # Sometimes swap one additional, agreeing group on a single change.
            add=(torch.rand_like(rid,dtype=torch.float32)<a.partial)&((var&(var-1))==0)&~same
            options=torch.tensor([[0,0],[2,4],[1,4],[0,0],[1,2],[0,0],[0,0]],device='cuda')
            var=var|(add.long()*options[var,torch.randint_like(rid,0,2)])
        other=torch.randint_like(rid,0,8)
        # enforce donor domain by cyclic random proposal with rejection
        if not hasattr(self,'domain'):
            from causalih.data import read_jsonl
            dom=[w['domain'] for w in read_jsonl('/task/discovery/discovery.worlds.jsonl.gz')][:self.per]
            dom=[d for i in range(0,len(dom),32) for _ in self.tags for d in dom[i:i+32]]
            self.domain=torch.tensor([sorted(set(dom)).index(d) for d in dom],device='cuda')
        def sample_world():
            if self.indices is None:return torch.randint_like(rid,0,self.n)
            return self.indices[torch.randint_like(rid,0,len(self.indices))]
        dw=sample_world()
        # Probability of a collision after 14 rounds < 1e-8 on balanced sets
        for _ in range(14):
            dw=torch.where(self.domain[dw]==self.domain[rid//32],sample_world(),dw)
        if a.matchtag:
            # Evaluation uses donors from the same distribution as recipients.
            dw=dw//(32*len(self.tags))*(32*len(self.tags))+(rid//1024%len(self.tags))*32+(dw%32)
        did=dw*32+24+(tgt&var)+(other&(7^var))
        source=rid
        if self.early:
            z=self.data['bit']
            source=rid+(((var&4)!=0)&(z[rid]*z[did]<0)).long()*m
        return torch.stack([source,did,var,tgt,rid],-1)

def allocate(k):
    return [i for i,sz in enumerate([k-2*(k//3),k//3,k//3]) for _ in range(sz)]
def make_linear(m,name,params):
    params[name+'w']=m.weight
    op=dict(op='linear',weight=name+'w')
    if m.bias is not None:
        params[name+'b']=m.bias
        op['bias']=name+'b'
    return op

class Feature(nn.Module):
    def __init__(self,ds,l,owners,a):
        super().__init__()
        self.l=l
        self.owners=owners
        self.index=torch.tensor(owners,device='cuda')
        self.bound=bound(ds.key,l)
        self.mu,self.pre=ds.stats(l,a.rank,a.reg,a.power,a.basis)
        self.norm=a.norm
        k=len(owners)
        self.linear=a.arch=='linear'
        self.extra=Extra(a) if a.expand else None
        width=self.extra.outwidth if self.extra else a.width
        self.nonlinear=a.before
        if self.linear:
            self.enc=nn.Sequential(nn.Linear(a.rank,k,bias=False))
        else:
            activation=nn.Identity() if a.arch=='factor' else nn.SiLU()
            self.enc=nn.Sequential(nn.Linear(a.rank,a.width),activation,nn.Linear(width,k))
            if a.arch=='tanh':self.enc.append(nn.Tanh())
        self.block=a.block
        self.blocks=[owners.count(g) for g in range(3)]
        self.spline=a.spline
        self.shared=a.shared
        if self.block:
            self.present=[i for i,n in enumerate(self.blocks) if n]
            self.expansion=nn.ModuleList(nn.Linear(n,self.block) for n in self.blocks if n)
            for mod in self.expansion:
                nn.init.normal_(mod.weight,std=1.3/math.sqrt(mod.in_features))
                nn.init.uniform_(mod.bias,-.4,.4)
                if self.spline:
                    with torch.no_grad():
                        centers=torch.linspace(-1.6,1.6,self.block)
                        w=torch.randn_like(mod.weight)
                        w=w/w.norm(dim=1,keepdim=True)
                        mod.weight.copy_(w*self.spline)
                        mod.bias.copy_(-centers*self.spline)
            if self.shared:
                self.heads=nn.ModuleList(nn.Linear(self.block,self.shared,bias=False) for _ in self.present)
            k=self.shared or len(self.present)*self.block
        self.decoder=nn.Linear(k,4096,bias=False)
        nn.init.normal_(self.decoder.weight,std=.07)
        self.gain=self.bound/64*math.sqrt(3/k)*a.scale
        self.drop=a.drop
        self.aux=a.aux
        self.noise=a.noise
        self.arch=a.arch
        if a.aux:
            self.auxhead=nn.Linear(width,3+4+3+6)
        self.regz=a.regz
        self.anchor=a.anchor
        if self.anchor:
            self.leaders=torch.tensor([owners.index(g) for g in sorted(set(owners))],device='cuda')
            self.truthidx=self.index[self.leaders]
        self.cuda()
    def encode(self,x):
        h=F.linear(x-self.mu,self.pre)
        h=F.dropout(h,self.drop,self.training)
        if self.training and self.noise:
            h=h+torch.randn_like(h)*self.noise
        if self.linear:return self.enc(h)
        h=self.enc[0](h)
        if self.norm:h=F.layer_norm(h,(h.shape[1],))
        if self.nonlinear or not self.extra:h=self.enc[1](h)
        if self.extra:h=self.extra(h)
        if self.aux and self.training:self.pred=self.auxhead(h)
        if self.anchor and self.training:
            logits=self.enc[2](h)
            self.logits=logits[:,self.leaders]
            return self.enc[3:](logits)
        return self.enc[2:](h)
    def forward(self,x,d,mask):
        z,y=self.encode(torch.cat([x,d])).chunk(2,dim=0)
        if self.regz and self.training:
            self.rawz=torch.cat([z,y])
        if self.block:
            u=torch.cat([z,y]).split(self.blocks,dim=-1)
            vals=[]
            for j,(g,mod) in enumerate(zip(self.present,self.expansion)):
                val=(torch.sigmoid if self.spline else F.silu)(mod(u[g]))
                if self.shared:val=self.heads[j](val)
                rec,don=val.chunk(2,0)
                vals.append((don-rec)*mask[:,g:g+1])
            coeff=sum(vals) if self.shared else torch.cat(vals,dim=-1)
        else:coeff=(y-z)*mask[:,self.index]
        delta=self.decoder(coeff)*self.gain
        return delta*(self.bound/(delta.norm(dim=-1,keepdim=True)+1e-6)).clamp(max=1.)
    def export(self,man,params):
        name=f'l{self.l}.'
        W=self.enc[0].weight@self.pre
        params[name+'enc']=W
        ops=[dict(op='linear',weight=name+'enc')]
        if not self.linear:
            params[name+'bias']=self.enc[0].bias-W@self.mu
            ops[0]['bias']=name+'bias'
            if self.norm:ops.append(dict(op='layernorm',eps=1e-5))
            if self.nonlinear or not self.extra:
                ops.append(dict(op='act',fn='identity' if self.arch=='factor' else 'silu'))
            if self.extra:ops.extend(self.extra.ops(params,name))
            ops.append(make_linear(self.enc[2],name+'out',params))
            if self.arch=='tanh':ops.append(dict(op='act',fn='tanh'))
        if self.block:
            dec=[]
            for j,(g,mod) in enumerate(zip(self.present,self.expansion)):
                prefix=name+str(g)
                block_ops=[make_linear(mod,prefix+'expand',params),dict(op='act',fn='sigmoid' if self.spline else 'silu')]
                if self.shared:
                    block_ops.append(make_linear(self.heads[j],prefix+'map',params))
                    label=name+'common'
                    params[label]=self.gain*self.decoder.weight
                else:
                    label=prefix+'dec'
                    params[label]=self.gain*self.decoder.weight[:,j*self.block:(j+1)*self.block]
                block_ops.append(dict(op='linear',weight=label))
                dec.append(dict(dims=[i for i,v in enumerate(self.owners) if v==g],ops=block_ops))
        else:
            params[name+'dec']=self.gain*self.decoder.weight
            dec=[dict(op='linear',weight=name+'dec')]
        add_site(man,self.l,self.owners,ops,dec)

def export(sites,model,k,root,early=None):
    if early:
        from branch import join
        man,params=join(early,model,k)
    else:man,params=new(model,k),{}
    for site in sites.values():site.export(man,params)
    return write(man,params,root)


class Orthogonal(nn.Module):
    # Joint DAS with a QR retraction of all group axes after each optimizer step.
    def __init__(self,ds,l,owners,a):
        super().__init__()
        self.l=l
        self.owners=owners
        self.index=torch.tensor(owners,device='cuda')
        self.bound=bound(ds.key,l)
        w=torch.randn(4096,len(owners),device='cuda')
        self.axes=nn.Parameter(torch.linalg.qr(w)[0])
    @torch.no_grad()
    def retract(self):
        q,r=torch.linalg.qr(self.axes)
        self.axes.copy_(q*r.diagonal().sign())
    def forward(self,x,d,mask):
        delta=((d-x)@self.axes*mask[:,self.index])@self.axes.T
        return delta*(self.bound/(delta.norm(dim=-1,keepdim=True)+1e-6)).clamp(max=1.)
    def export(self,man,params):
        self.retract()
        name=f'l{self.l}.'
        params[name+'enc']=self.axes.T
        params[name+'dec']=self.axes
        add_site(man,self.l,self.owners,[dict(op='linear',weight=name+'enc')],[dict(op='linear',weight=name+'dec')])

def features(ds,layers,a):
    k=a.k-getattr(ds,"early_cost",0) if not a.latent else a.latent
    counts=[k//len(layers)+int(i<k%len(layers)) for i in range(len(layers))]
    from prototypes import Prototypes
    cls=Orthogonal if a.arch=='das' else Prototypes if a.arch=='vq' else Feature
    if a.layout:
        assignments=[list(map(int,c)) for c in a.layout.split(',')]
        assert len(layers)==len(assignments)
        assert all(is_==sorted(is_) for is_ in assignments)
        assert sum(map(len,assignments))<=k
    else:assignments=[allocate(s) for s in counts]
    return {l:cls(ds,l,assignment,a) for l,assignment in zip(layers,assignments)}

def make_opt(sites,a):
    dec,enc=[],[]
    for site in sites.values():
        for n,p in site.named_parameters():
            (dec if 'decoder' in n else enc).append(p)
    return torch.optim.AdamW([dict(params=dec,lr=a.dlr),dict(params=enc,lr=a.lr)],betas=(.9,.97),weight_decay=a.wd,fused=True)

def stepfn(ds,tail,sites,a):
    first=min(sites)
    offset=first-ds.first
    bit=torch.tensor([4,2,1],device='cuda')
    sel=torch.arange(1,7,device='cuda')
    read=torch.arange(4,device='cuda')
    regularize=a.aux or a.regz or a.anchor
    def step(idx,w):
        source,did,var,tgt,rid=idx.unbind(-1)
        mask=(var[:,None]&bit)!=0
        d=ds.data
        kv=ds.current_kv if ds.stream else d['kv'][source,offset:]
        if kv.dtype==torch.uint8:kv=kv.view(torch.float8_e4m3fn).bfloat16()
        data=dict(h=d['h'][source,offset:offset+1],length=d['length'][rid],ids=d['ids'][rid],kv=kv,co=d['co'][source,offset:])
        target=d['p'][tgt]
        p0=d['p'][rid]
        if a.pres:
            target=torch.where((((target-p0).abs().sum(-1,keepdim=True))<=.2),p0,target)
        def make_labels(rec):
            both=torch.cat([rec,did])
            truth=((both[:,None]&bit)==0).float()
            gold=None
            if a.aux:
                p=d['p'][both]
                changes=(d['p'][both[:,None]^sel]-p[:,None,:]).abs().sum(-1)/2
                if a.single:
                    # Avoid even supplying the auxiliary change head with joint changes.
                    changes=changes*((sel&(sel-1))==0)
                gold=torch.cat([truth,(both[:,None]//8%4==read).float(),p[:,:3],changes.clamp(max=1)],-1)
            return truth,gold
        if regularize:
            rec=rid
            if a.swapaux and ds.early:rec=(rid&~4)|(tgt&4)
            origin_labels=make_labels(rec)
            later_labels=make_labels(tgt) if a.swapaux else origin_labels
        auxloss=[]
        norms=[]
        def intervene(x,l):
            if l not in sites:return x
            f=sites[l]
            delta=f(x.float(),d['h'][did,l-ds.first].float(),mask)
            norms.append(delta.norm(dim=1)/f.bound)
            if a.align:
                opt=d['h'][tgt,l-ds.first].float()-x.float()
                scale=f.bound
                auxloss.append(a.align*((delta-opt).norm(dim=1)/(scale+opt.norm(dim=1))).square().mean())
            if regularize:
                truth,gold=(origin_labels if l==first else later_labels)
            if a.anchor and (l==first or a.anchorall):
                auxloss.append(a.anchor*F.binary_cross_entropy_with_logits(f.logits*2,truth[:,f.truthidx]))
            if a.aux:
                auxloss.append(a.aux*F.binary_cross_entropy_with_logits(f.pred,gold))
            if a.regz:
                targetz=truth[:,f.index]*2-1
                auxloss.append(a.regz*(f.rawz-targetz).square().mean())
            return (x.float()+delta).to(x.dtype)
        lp=tail.forward(data,first,intervene,offset=first)
        p=lp.exp()
        kl=(target*(target.clamp_min(1e-8).log()-lp.clamp_min(-70))).sum(-1).clamp_min(0.)
        tv=((p-target).square()+1.e-5).sqrt().sum(-1)*.5
        mag=(target-p0).abs().sum(-1)*.5
        reg=torch.stack(norms).square().mean()
        loss=(tv*(1-w)+w*((kl*a.klscale+1).sqrt()-1)).mean()+a.penalty*reg
        if auxloss:loss=loss+sum(auxloss)/len(sites)
        loss.backward()
        change=(mag>=.25).float()
        return torch.stack([loss,kl.mean(),tv.mean(),1-(tv*change).sum()/((mag*change).sum()+.01),reg.sqrt()]).detach()
    return step

def train(ds,tail,dev,a):
    torch.manual_seed(a.seed)
    layers=[int(x) for x in a.layers.split(',')]
    print(timestr(),'config',vars(a))
    t0=time.time()
    sites=features(ds,layers,a)
    schedule=ds.sampling(a)
    optim=make_opt(sites,a)
    if ds.stream:
        from stream import KVStream
        loader=KVStream(ds.data['kv'],schedule,min(sites)-ds.first)
        ds.current_kv=loader.output
        loader.advance(0)
    step=stepfn(ds,tail,sites,a)
    maps=copy.deepcopy(sites)
    avg=[p for f in maps.values() for p in f.parameters()]
    params=[p for f in sites.values() for p in f.parameters()]
    ix=schedule[0].clone()
    wt=torch.tensor(a.kl,device='cuda')
    def bw():
        optim.zero_grad(set_to_none=True)
        return step(ix,wt)
    if not a.eager:
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): z=bw()
        torch.cuda.current_stream().wait_stream(s)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            z=bw()
    print(timestr(),'training','setup',round(time.time()-t0,2),'mem',round(torch.cuda.max_memory_allocated()/1e9,2))
    log=[]
    t0=time.time()
    reports=[]
    for i in range(a.steps):
        if ds.stream and i:loader.advance(i)
        ix.copy_(schedule[i])
        frac=i/a.steps
        if a.arch=='vq':
            for f in sites.values():f.mix.fill_(min(1.,frac/max(a.anneal,.0001)))
        wt.fill_(a.lastkl+(a.kl-a.lastkl)*max(0,1-1.25*frac))
        if a.eager:z=bw()
        else:g.replay()
        log.append(z.clone())
        # decay learning rate
        rate=min(1.,(i+3)/a.warm)*(.12+.88*(.5+.5*math.cos(math.pi*frac)))
        optim.param_groups[0]['lr']=a.dlr*rate
        optim.param_groups[1]['lr']=a.lr*rate
        torch.nn.utils.clip_grad_norm_(params,5.)
        optim.step()
        if a.arch=='das':
            for f in sites.values():f.retract()
        with torch.no_grad():
            torch._foreach_lerp_(avg,params,max(1/(i+1),a.ema))
        test=(i+1==a.steps) or (a.eval and (i+1)%a.eval==0)
        if test or (i+1)%100==0:
            stats=torch.stack(log).mean(0).tolist()
            print(timestr(),i+1,'loss/kl/tv/F/rms',' '.join('%.4f'%s for s in stats),'ms',round((time.time()-t0)/len(log)*1000,2))
            log=[]
            t0=time.time()
            if not math.isfinite(stats[0]):return []
        if test:
            for f in maps.values():f.eval()
            root=f'runs/{a.name}'+(f'-{i+1}' if i+1<a.steps else '')
            path=export(maps,a.model,a.k,root,a.early)
            saveto=(path+'/pred.npy') if getattr(a,'savepred',False) else None
            rep=dev.ev(tail,dev.sites(root,a.k),save=saveto)
            table(rep)
            print('Saved',root)
            if hasattr(dev,'shift'):
                shifted=dev.shift.ev(tail,dev.sites(root,a.k))
                print('SHIFT',brief(shifted))
                with open(path+'/shift.json','w') as fp:json.dump(shifted,fp,indent=1)
            with open(path+'/fit.json','w') as fp:json.dump(dict(config=vars(a),step=i+1,dev=rep),fp,indent=1)
            reports.append(rep)
            t0=time.time()
    if ds.stream:
        loader.finish()
        del ds.current_kv
    return reports

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--name',default='test')
    p.add_argument('--tag',default='disc')
    p.add_argument('--early',default='')
    p.add_argument('--layers',default='')
    p.add_argument('--k',type=int,default=4)
    p.add_argument('--expand',type=int,default=0)
    p.add_argument('--before',action='store_true')
    p.add_argument('--post',action='store_true')
    p.add_argument('--gate',action='store_true')
    p.add_argument('--res',action='store_true')
    p.add_argument('--shared',type=int,default=0)
    p.add_argument('--spline',type=float,default=0.)
    p.add_argument('--layout',default='')
    p.add_argument('--latent',type=int,default=0)
    p.add_argument('--rank',type=int,default=768)
    p.add_argument('--power',type=float,default=.43)
    p.add_argument('--reg',type=float,default=.03)
    p.add_argument('--drop',type=float,default=.08)
    p.add_argument('--prototypes',type=int,default=8)
    p.add_argument('--anneal',type=float,default=.48)
    p.add_argument('--temperature',type=float,default=.55)
    p.add_argument('--basis',default='pca')
    p.add_argument('--norm',action='store_true')
    p.add_argument('--origin',type=float,default=0)
    p.add_argument('--matchtag',action='store_true')
    p.add_argument('--hard',type=float,default=0)
    p.add_argument('--aux',type=float,default=0)
    p.add_argument('--align',type=float,default=0)
    p.add_argument('--partial',type=float,default=0.)
    p.add_argument('--anchor',type=float,default=0.)
    p.add_argument('--anchorall',action='store_true')
    p.add_argument('--swapaux',action='store_true')
    p.add_argument('--regz',type=float,default=0)
    p.add_argument('--noise',type=float,default=0)
    p.add_argument('--pres',action='store_true')
    p.add_argument('--down',type=float,default=0)
    p.add_argument('--block',type=int,default=0)
    p.add_argument('--no_honly',action='store_true')
    p.add_argument('--single',action='store_true')
    p.add_argument('--joint',action='store_true')
    p.add_argument('--arch',default='tanh')
    p.add_argument('--width',type=int,default=56)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--penalty',type=float,default=.008)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--bs',type=int,default=384)
    p.add_argument('--eval',type=int,default=0)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--dlr',type=float,default=.025)
    p.add_argument('--wd',type=float,default=.02)
    p.add_argument('--ema',type=float,default=.05)
    p.add_argument('--warm',type=int,default=30)
    p.add_argument('--kl',type=float,default=.86)
    p.add_argument('--lastkl',type=float,default=.1)
    p.add_argument('--klscale',type=float,default=1.)
    p.add_argument('--keep',type=float,default=.12)
    p.add_argument('--same',type=float,default=.12)
    p.add_argument('--balance',type=float,default=.75)
    p.add_argument('--single_weight',type=float,default=1.)
    p.add_argument('--axis',type=float,default=0)
    p.add_argument('--tvweight',type=float,default=.4)
    p.add_argument('--floor',type=float,default=.04)
    p.add_argument('--thin',type=int,default=0)
    p.add_argument('--stream',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--eager',action='store_true')
    p.add_argument('--sweep',default='')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--shift',action='store_true')
    return p
def main():
    a=parser().parse_args()
    if not a.layers:a.layers='24' if model_key(a.model)==MODELS[0] else '17'
    args=[a]
    if a.sweep:
        args=[argparse.Namespace(**(vars(a)|b)) for b in json.load(open(a.sweep))]
    first=min(int(l) for c in args for l in c.layers.split(','))
    t=Tail(a.model,first)
    dev=Dev(a.model,first,early=a.early)
    last=max(int(l) for c in args for l in c.layers.split(','))
    if a.shift:
        dev.shift=Dev(a.model,first,variant='shift',early=a.early)
    ds=Data(a.model,first,a.n,a.tag,not a.full,a.stream,last,a.early,a.thin,t)
    for c in args:
        if c.resume and os.path.isfile(f'runs/{c.name}/artifacts/{model_key(c.model)}/k{c.k}/fit.json'):
            print('Already trained',c.name)
            continue
        train(ds,t,dev,c)
        gc.collect()
        if a.resume:torch.cuda.empty_cache()
if __name__=='__main__':main()
