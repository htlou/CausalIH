"""Low-rank additive codecs. All decisions use one shared encoder per site
and the same decoder columns for each group across readouts."""
import math,torch
from torch import nn
import torch.nn.functional as F
from causalih.scm import VARIABLES
from causalih.train import SiteSpec,export_artifact

class Feature(nn.Module):
    def __init__(self,x,B,k,hid=0,mode='linear',group=None,scale=1.):
        super().__init__()
        self.mode=mode; self.B=B; self.k=k;self.hid=hid
        d=x.shape[1]
        x=x.float()
        self.register_buffer('mean',x.mean(0))
        self.register_buffer('inv',x.std(0).square().mean().rsqrt())
        if 'predict' in mode or 'metric' in mode:
            from geometry import transform
            self.register_buffer('transform',transform(x,self.mean,self.inv,mode))
        if 'decor' in mode:
            # Fractional whitening of only the highest-variance components.
            # Fold this transformation into the first linear during export.
            if 'style' in mode or 'repeat' in mode:
                from geometry import nuisance
                s=nuisance(x,mode)
                s=s-s.mean(0)+self.mean.cuda()
            elif 'world' in mode:
                # Variance of state-averaged presentations. The eight rows
                # in the state axis have identical readouts and codebooks.
                s=x.view(-1,8,4,d).mean(1).reshape(-1,d).cuda()
            elif 'full' in mode:
                order=torch.randperm(len(x),generator=torch.Generator().manual_seed(511))
                s=x[order[:65536]].cuda()
            else:
                s=x[torch.linspace(0,len(x)-1,min(32768,len(x))).long()].cuda()
            s=(s-self.mean.cuda())*self.inv.cuda()
            eig,basis=torch.linalg.eigh(s.T@s/len(s))
            keep=512 if ('full' in mode or 'world' in mode) else 256
            power=.5 if 'white' in mode else .2 if 'mild' in mode else .32
            self.register_buffer('basis',basis[:,-keep:].cpu().contiguous())
            shrink=eig[-keep:].clamp_min(1.).pow(-power)-1.
            self.register_buffer('shrink',shrink.cpu())
        if 'diag' in mode:
            self.inv=(x.var(0)+.15/self.inv.square()).rsqrt()
        if group is None:group=(torch.arange(k)%3).tolist()
        self.groups={g:[j for j,i in enumerate(group) if i==t] for t,g in enumerate(VARIABLES)}
        self.register_buffer('group',torch.tensor(group))
        self.W=nn.Parameter(torch.randn(hid or k,d)/math.sqrt(d))
        if hid:
            self.b=nn.Parameter(torch.zeros(hid))
            self.V=nn.Parameter(torch.randn(k,hid)/math.sqrt(hid))
        self.D=nn.Parameter(torch.randn(d,k)*.05)
        self.mul=B/math.sqrt(d*max(1,k/3))*scale
        self.drop=0.
        if 'res' in self.mode:
            self.U=nn.Parameter(torch.randn(hid,hid)/math.sqrt(hid))
            self.R=nn.Parameter(torch.randn(hid,hid)/math.sqrt(hid)*.12)
        if 'gate' in self.mode:
            self.ingate=nn.Parameter(torch.randn(hid,hid)/math.sqrt(hid))
            self.inup=nn.Parameter(torch.randn(hid,hid)/math.sqrt(hid))
            self.down=nn.Parameter(torch.randn(hid,hid)*.12/math.sqrt(hid))
    def encode(self,x):
        x=(x-self.mean)*self.inv
        if hasattr(self,'transform'):x=x@self.transform
        if hasattr(self,'basis'):x=x+((x@self.basis)*self.shrink)@self.basis.T
        if 'cosine' in self.mode:x=x*(x.square().mean(-1,keepdim=True)+.1).rsqrt()
        if self.drop and torch.is_grad_enabled():
            # Matched dropout masks across a donor-recipient pair.
            x=x*F.dropout(torch.ones_like(x[:x.size(0)//2]),p=self.drop).repeat(2,1)
        a=F.linear(x,self.W,self.b if self.hid else None)
        if self.hid:
            if 'ln' in self.mode:a=F.layer_norm(a,(self.hid,))
            a=F.gelu(a)
            if 'res' in self.mode:a=a+F.linear(F.gelu(F.linear(a,self.U)),self.R)
            if 'gate' in self.mode:
                y=F.layer_norm(a,(self.hid,))
                a=a+F.linear(F.silu(F.linear(y,self.ingate))*F.linear(y,self.inup),self.down)
            a=F.linear(a,self.V)
        self.logits=a
        if 'tanh' in self.mode:a=torch.tanh(a)
        return a
    def delta(self,x,xd,mask):
        z=self.encode(torch.cat([x,xd])).chunk(2)
        dz=(z[1]-z[0])*mask[:,self.group]
        return F.linear(dz,self.D*self.mul)
    def export_ops(self,prefix):
        w=lambda key:prefix+'.'+key
        def out(t):return t.detach().float().cpu().contiguous()
        weight=self.W
        if hasattr(self,'transform'):weight=weight@self.transform.T
        if hasattr(self,'basis'):weight=weight+((weight@self.basis)*self.shrink)@self.basis.T
        ts={w('mean'):out(-self.mean),w('W'):out(weight*self.inv),w('D'):out(self.D*self.mul)}
        enc=[{'op':'add','bias':w('mean')},{'op':'linear','weight':w('W')}]
        if 'cosine' in self.mode:
            assert self.inv.ndim==0 and not hasattr(self,'basis')
            ts[w('W')]=out(weight)
            enc.insert(1,dict(op='rmsnorm',eps=float(.1/self.inv.square())))
        if self.hid:
            ts[w('b')]=out(self.b)
            enc[-1]['bias']=w('b')
            if getattr(self,'shared',False):
                assert self.inv.ndim==0 and 'cosine' not in self.mode
                ts.pop(w('W'))
                ts['shared.W']=out(weight)
                enc[-1]=dict(op='linear',weight='shared.W')
                ts[w('factor')]=out(self.inv.repeat(self.hid))
                enc.append(dict(op='scale',weight=w('factor'),bias=w('b')))
            if 'ln' in self.mode:enc.append(dict(op='layernorm',eps=1.e-5))
            enc.append(dict(op='act',fn='gelu'))
            if 'res' in self.mode:
                ts[w('U')]=out(self.U)
                ts[w('R')]=out(self.R)
                enc.append(dict(op='residual',body=[dict(op='linear',weight=w('U')),
                    dict(op='act',fn='gelu'),dict(op='linear',weight=w('R'))]))
            if 'gate' in self.mode:
                for key in ('ingate','inup','down'):ts[w(key)]=out(getattr(self,key))
                enc.append(dict(op='residual',body=[dict(op='layernorm',eps=1.e-5),
                    dict(op='glu',fn='silu',gate=dict(op='linear',weight=w('ingate')),
                         up=dict(op='linear',weight=w('inup'))),
                    dict(op='linear',weight=w('down'))]))
            ts[w('V')]=out(self.V)
            enc.append(dict(op='linear',weight=w('V')))
        if 'tanh' in self.mode:enc.append(dict(op='act',fn='tanh'))
        spec=dict(input_dim=4096,latent_dim=self.k,encoder=enc,decoder=[dict(op='linear',weight=w('D'))])
        return spec,ts

class Features(nn.Module):
    def __init__(self,ls,codecs):
        super().__init__()
        self.ls=ls
        self.sites=nn.ModuleList(codecs)
    def params(self,lr=.0007,dlr=.02,vlr=.005):
        pars=[]
        for c in self.sites:
            if isinstance(c,Projection):
                pars.append(dict(params=[c.W],lr=lr))
                continue
            pars+=[dict(params=[c.W],lr=lr),dict(params=[c.D],lr=dlr)]
            if c.hid:pars.append(dict(params=[c.V,c.b],lr=vlr))
            if hasattr(c,'U'):pars.append(dict(params=[c.U,c.R],lr=vlr*.45))
            if hasattr(c,'ingate'):pars.append(dict(params=[c.ingate,c.inup,c.down],lr=vlr*.36))
            if hasattr(c,'mix'):pars.append(dict(params=[c.mix,c.slope,c.bias],lr=vlr*1.5))
        # Reused matrices are optimized only once.
        seen=set()
        for g in pars:
            g['params']=[p for p in g['params'] if id(p) not in seen]
            seen.update(id(p) for p in g['params'])
        return [g for g in pars if g['params']]
    def export(self,path,m,budget,notes):
        budget=next(b for b in (4,16,64,256) if b>=budget)
        return export_artifact(path,m,budget,[SiteSpec('s'+str(L),L,'decision',f,f.groups) for L,f in zip(self.ls,self.sites)],notes=notes)
    def edit(self,L,h,donors,mask,norms):
        if L not in self.ls:return h
        i=self.ls.index(L);c=self.sites[i]
        x=h.float();delta=c.delta(x,donors[:,i].float(),mask)
        c.shift=delta
        n=delta.norm(dim=-1,keepdim=True)
        norms.append(n/c.B)
        delta=delta*torch.clamp(c.B/(n+1e-6),max=1.)
        c.edited=x+delta
        return c.edited.to(h.dtype)

def run(tail,fts,h,cs,kv,adj,opt,donors,mask):
    norms=[]
    def edit(L,h):
        return fts.edit(L,h,donors,mask,norms)
    p,lp=tail(min(fts.ls),h,cs,kv,adj,opt,intervene=edit)
    return p,lp,torch.cat(norms,1)

class Curve(Feature):
    """One smooth residual-space curve per signed scalar. The scalar coordinate
    gives an ordered position along a curve of learned displacement directions.
    Sum over coordinates within each variable, and over the swapped variables.
    """
    def __init__(self,x,B,k,hid,mode,group=None,scale=1.,width=6):
        super().__init__(x,B,k,hid,mode,group,scale)
        self.width=width
        thresholds=torch.linspace(-1.4,1.4,width)
        self.register_buffer('offset',thresholds)
        self.sharp=2.5
        self.D=nn.Parameter(torch.randn(4096,k*width)*.05)
        self.mul/=math.sqrt(width*.65)
    def phi(self,z):
        return torch.tanh(self.sharp*(z[:,:,None]-self.offset))
    def delta(self,x,xd,mask):
        y=self.phi(self.encode(torch.cat([x,xd]))).chunk(2)
        dz=(y[1]-y[0])*mask[:,self.group,None]
        return F.linear(dz.flatten(1),self.D*self.mul)
    def export_ops(self,prefix):
        spec,ts=super().export_ops(prefix)
        spec.pop('decoder')
        dw=ts.pop(prefix+'.D')
        blocks=[]
        ts[prefix+'.s']=torch.full((self.width,1),self.sharp)
        ts[prefix+'.bcurve']=(-self.offset*self.sharp).cpu()
        for j in range(self.k):
            nm=prefix+'.D'+str(j)
            ts[nm]=dw[:,j*self.width:(j+1)*self.width].contiguous()
            blocks.append(dict(dims=[j],ops=[
                dict(op='linear',weight=prefix+'.s',bias=prefix+'.bcurve'),
                dict(op='act',fn='tanh'),
                dict(op='linear',weight=nm)]))
        spec['decoder_blocks']=blocks
        return spec,ts

class Projection(nn.Module):
    """Single shared orthonormal row frame with disjoint group assignments.
    Initialize with 3 orthogonalized mean differences, complete the frame randomly,
    then use small Adam steps with a QR retraction.
    """
    def __init__(self,x,B,k,hid,mode,group=None):
        super().__init__()
        self.k=k;self.B=B;self.hid=0
        if group is None:group=(torch.arange(k)%3).tolist()
        self.groups={g:[j for j,i in enumerate(group) if i==t] for t,g in enumerate(VARIABLES)}
        self.register_buffer('group',torch.tensor(group))
        h=x.float().view(-1,2,2,2,4,4096)
        dif=torch.stack([-h.mean(tuple(j for j in range(5) if j!=i)).diff(dim=0)[0] for i in (1,2,3)])
        W=torch.randn(k,4096)
        W[:min(k,3)]=dif[:min(k,3)]
        self.W=nn.Parameter(torch.linalg.qr(W.T)[0].T.contiguous())
    def delta(self,x,xd,mask):
        r=(xd-x)@self.W.T
        return (r*mask[:,self.group])@self.W
    def export_ops(self,prefix):
        W=self.W.detach().cpu().float()
        ew=prefix+'.E';dw=prefix+'.D'
        return dict(input_dim=4096,latent_dim=self.k,encoder=[dict(op='linear',weight=ew)],
            decoder=[dict(op='linear',weight=dw)]),{ew:W.contiguous().clone(),dw:W.T.contiguous().clone()}
    @torch.no_grad()
    def retract(self):
        q,r=torch.linalg.qr(self.W.T)
        self.W.copy_((q*r.diagonal().sign()).T)

class Dictionary(Feature):
    """Group-separable smooth decoders sharing a small set of output directions.
    Trainable tanh bases are initialized with ordered offsets. The first affine
    layers are block diagonal across variable groups. No joint decoder."""
    def __init__(self,x,B,k,hid,mode,group=None,scale=1.,width=14,rank=16):
        super().__init__(x,B,k,hid,mode,group,scale)
        self.width=width;self.rank=rank
        self.slope=nn.Parameter(torch.eye(k).repeat_interleave(width,0)*2.5+.05*torch.randn(width*k,k))
        self.bias=nn.Parameter(torch.linspace(-3.5,3.5,width).repeat(k))
        self.register_buffer('coupling',self.group[:,None].eq(self.group).repeat_interleave(width,0).float())
        self.mix=nn.Parameter(torch.randn(rank,k*width)*(.7/math.sqrt(k*width/3)))
        self.D=nn.Parameter(torch.randn(4096,rank)*.05)
        self.mul=B/64./math.sqrt(rank)*scale
    def delta(self,x,xd,mask):
        z=self.encode(torch.cat([x,xd]))
        phi=torch.tanh(F.linear(z,self.slope*self.coupling,self.bias))
        yr,yd=phi.chunk(2)
        dz=(yd-yr)*mask[:,self.group].repeat_interleave(self.width,1)
        return F.linear(F.linear(dz,self.mix),self.D*self.mul)
    def export_ops(self,prefix):
        spec,ts=super().export_ops(prefix)
        spec.pop('decoder')
        last=prefix+'.D'
        mul=1.
        if getattr(self,'shared',False):
            ts.pop(last)
            last='shared.D'
            ts[last]=self.D.detach().float().cpu()
            mul=self.mul
        blocks=[]
        for g,dims in self.groups.items():
            if not dims:continue
            key=prefix+'.'+g
            rows=[j*self.width+i for j in dims for i in range(self.width)]
            ts[key+'.mix']=(self.mix.detach().cpu()[:,rows]*mul).contiguous()
            ts[key+'.slope']=self.slope.detach().cpu()[rows][:,dims].contiguous()
            ts[key+'.bias']=self.bias.detach().cpu()[rows].contiguous()
            blocks.append(dict(dims=dims,ops=[
                dict(op='linear',weight=key+'.slope',bias=key+'.bias'),
                dict(op='act',fn='tanh'),
                dict(op='linear',weight=key+'.mix'),
                dict(op='linear',weight=last)]))
        spec['decoder_blocks']=blocks
        return spec,ts
