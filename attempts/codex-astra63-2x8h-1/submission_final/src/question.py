"""Pre-codebook experiment for Llama.

At block 13 retain a suffix beginning at the last token of the question.
For blocks 14--17 replay the entire suffix, using the cached K,V of the
unchanged prefix. Later query-to-decision propagation via other positions is
ignored for search, and measured by full forward passes as a check.
"""
import torch,time,sys,os,pickle,json
from torch import nn
import torch.nn.functional as F
from extract import pack,collate,block,rotate,save
from causalih.models import load_model,load_lock,model_info
from features import Features,Feature
from design import Design,short,training_indices
from tail import read,bounds,Tail,CudaCall,start_layer
from fit import metrics
from probe import states
from causalih.scm import VARIABLES
from causalih.train import SiteSpec,export_artifact
from causalih.evaluate import score_artifact
from causalih.render import SITE_POSITIONS
m='llama3.1-8b';L=13;E=17
qidx=SITE_POSITIONS.index('q_end')

@torch.no_grad()
def prepare(split,bs=18):
    path=f'cache/{m}/{split}'
    pp=list(map(pack,pickle.load(open(path+'.inputs','rb'))))
    model=load_model(model_info(load_lock(),m))
    mod=model.model
    n=len(pp);R=len(pp[0][3]);bsize=n*R
    nk=2048 if split=='dev' else bsize
    if R==1:bs=bs*2
    T=((max(len(p[0]) for p in pp[:nk//R])+7)//8)*8
    S=((max(z[-1]-z[qidx]+1 for p in pp for z in p[3])+7)//8)*8
    print(time.ctime(),split,n,R,T,S,bs)
    qh=torch.zeros(bsize,4096,dtype=torch.bfloat16)
    h0=torch.zeros(nk,S,4096,dtype=torch.bfloat16)
    mask=torch.zeros(nk,T,dtype=torch.bool)
    csr=torch.zeros(nk,2,S,128,dtype=torch.bfloat16)
    last=torch.zeros(nk,dtype=torch.long)
    kv=torch.zeros(nk//R,E-L,2,8,T,128,dtype=torch.bfloat16)
    print('size',kv.numel()*2/1e9,h0.numel()*2/1e9)
    order=sorted(range(nk//R),key=lambda j:-len(pp[j][0]))+sorted(range(nk//R,n),key=lambda j:-len(pp[j][0]))
    for i in range(0,n,bs):
        idx=order[i:i+bs]
        b=collate([pp[j] for j in idx]);B=len(idx);tt=b.pos.size(1)
        h=mod.embed_tokens(b.ids)
        c,s=mod.rotary_emb(h,b.pos)
        c,s=c[:,:,None],s[:,:,None]
        isrec=torch.tensor(idx)<nk//R
        ii=(torch.tensor(idx)[:,None]*R+torch.arange(R)).flatten()
        qq=b.site[:,:,qidx]
        for l,layer in enumerate(mod.layers[:E+1]):
            if l>L:
                if not isrec.any():break
                a=layer.self_attn;y=layer.input_layernorm(h)
                k=rotate(a.k_proj(y).view(B,tt,8,128),c,s)
                v=a.v_proj(y).view(B,tt,8,128)
                src=torch.stack([k,v],1).transpose(2,3)
                dest=torch.tensor(idx)[isrec]
                kv[dest,l-L-1,:,:,:min(tt,T)]=src[:len(dest),:,:,:T].cpu()
                if l==E:break
            h,_=block(layer,h,b,c,s)
            if l==L:
                qh[ii]=h[b.ar,qq].flatten(0,1).cpu()
                if not isrec.any():break
                # Suffix slots past the decision are padded, hence never read.
                jj=ii[ii<nk];sz=len(jj)
                q=(qq.unsqueeze(-1)+torch.arange(S,device=h.device)).clamp_max(tt-1)
                last[jj]=(b.last-qq).flatten()[:sz].cpu()
                h0[jj]=h[b.ar.unsqueeze(-1),q].flatten(0,1)[:sz].cpu()
                csr[jj]=torch.stack([z[:,:,0][b.ar.unsqueeze(-1),q] for z in [c,s]],2).flatten(0,1)[:sz].cpu()
                pm=b.am[:,0][b.ar,qq]&(torch.arange(tt,device=h.device)!=qq[:,:,None])
                mask[jj,:min(tt,T)]=pm.flatten(0,1)[:sz,:T].cpu()
        if i%(bs*8)==0:print(time.ctime(),i,n)
    save(dict(kv=kv,h0=h0,mask=mask,cs=csr,qh=qh,last=last),path+'.question')
    print(time.ctime(),split,'saved')

def apply_suffix(layer,h,c,s,kv,am):
    B,T=h.shape[:2]
    x=layer.input_layernorm(h);a=layer.self_attn
    q=rotate(a.q_proj(x).view(B,T,32,128),c,s).transpose(1,2)
    k=rotate(a.k_proj(x).view(B,T,8,128),c,s).transpose(1,2)
    v=a.v_proj(x).view(B,T,8,128).transpose(1,2)
    kp=torch.cat([kv[:,0],k],2).repeat_interleave(4,1)
    vp=torch.cat([kv[:,1],v],2).repeat_interleave(4,1)
    y=F.scaled_dot_product_attention(q,kp,vp,attn_mask=am)
    h=h+a.o_proj(y.transpose(1,2).reshape(B,T,-1))
    return h+layer.mlp(layer.post_attention_layernorm(h))

class Question(Feature):
    """Use the last c latents as recipient-only conditioning signals."""
    def __init__(self,x,k,hid,ctx):
        B=float(json.load(open('/task/bounds/'+m+'.json'))['bounds'][str(L)]['q_end'])
        group=[i%3 for i in range(k-ctx)]+[3]*ctx
        super().__init__(x,B,k,hid,'ln',group)
        self.ctx=ctx
        if ctx:
            self.gate=nn.Parameter(torch.randn(48,ctx)/ctx**.5)
            self.up=nn.Parameter(torch.randn(48,k-ctx)/(k-ctx)**.5)
            self.D=nn.Parameter(torch.randn(4096,48)*.05)
            self.mul=B/64/48**.5*2
            self.groups['context']=list(range(k-ctx,k))
    def delta(self,x,xd,mask):
        if not self.ctx:return super().delta(x,xd,mask)
        r,d=self.encode(torch.cat([x,xd])).chunk(2)
        dg=(d[:,:-self.ctx]-r[:,:-self.ctx])*mask[:,self.group[:-self.ctx]]
        return F.linear(torch.sigmoid(F.linear(r[:,-self.ctx:],self.gate))*F.linear(dg,self.up),self.D*self.mul)
    def export_ops(self,prefix):
        spec,ts=super().export_ops(prefix)
        if self.ctx:
            ts[prefix+'.gate']=F.pad(self.gate.detach().cpu(),(self.k-self.ctx,0))
            ts[prefix+'.up']=F.pad(self.up.detach().cpu(),(0,self.ctx))
            spec['decoder'].insert(0,dict(op='glu',fn='sigmoid',
                gate=dict(op='linear',weight=prefix+'.gate'),up=dict(op='linear',weight=prefix+'.up')))
        return spec,ts

if __name__=='__main__' and sys.argv[1]=='prepare':
    torch.set_num_threads(6)
    for split in sys.argv[2:]:prepare(split,16)

def experiment(names,bs=16,steps=700):
    import math
    torch.set_num_threads(5)
    train=Design(m,1)
    q=read(m,'d00','question')
    tail=Tail(m,L,train.subset())
    print(time.ctime(),'loaded',torch.cuda.mem_get_info())
    h0,mask,cos,last,prefix,hq=[q[k].cuda() for k in ('h0','mask','cs','last','kv','qh')]
    off=E-start_layer(m)
    kv=train.kvs[0][:,off:].contiguous().cuda()
    cs,adj,opt,tgt=train.cs.cuda(),train.adj[:,off:].cuda(),train.opt.cuda(),train.p.cuda()
    ar=torch.arange(bs,device='cuda')
    tab=states().cuda()
    def suffix(rr,x):
        B=len(x)
        y=torch.cat([x[:,None],h0[rr,1:]],1)
        S=y.size(1)
        attn=torch.cat([mask[rr,None].expand(-1,S,-1),
            torch.ones(S,S,dtype=torch.bool,device='cuda').tril().expand(B,-1,-1)],-1)[:,None]
        c,s=cos[rr,:, :,None].unbind(1)
        for j in range(E-L):
            y=apply_suffix(tail.layers[j],y,c,s,prefix[rr//4,j],attn)
        return y[ar,last[rr]]
    # Reproduction of clean decision states is a check on masks and branching.
    clean=suffix(ar,hq[:bs]).float()
    ref=train.h(E)[:bs].float().cuda()
    print('clean check',F.cosine_similarity(clean,ref).mean().item(),((clean-ref).norm(dim=1)/ref.norm(dim=1)).mean().item())
    for name in names:
        torch.manual_seed(127)
        ctx=4 if name=='qgate' else 0
        hid=0 if name=='qlin' else 128
        f=Question(q['qh'],16,hid,ctx)
        fts=Features([L],[f]).cuda()
        params=fts.params(.00055,.017,.004)
        if ctx:params.append(dict(params=[f.gate,f.up],lr=.008))
        optimizer=torch.optim.AdamW(params,betas=(.9,.98),weight_decay=.03,fused=True)
        lrs=[g['lr'] for g in optimizer.param_groups]
        def step(rr,dd,swap,tt,ratio):
            fts.zero_grad(set_to_none=True)
            norms=[]
            new=fts.edit(L,hq[rr],hq[dd,None],swap,norms)
            h=suffix(rr,new)
            p,lp=tail(E,h,cs[rr],kv[rr],adj[rr],opt[rr])
            loss,st=metrics(p,lp,tgt[tt],norms[0],ratio,.05,.3)
            scores=f.logits[:,:3]*tab[torch.cat([rr,dd])//4%8]
            loss+=.22*(F.softplus(-2*scores)+.02*scores).mean()
            loss.backward()
            return st
        bw=CudaCall(step)
        draws=training_indices(train.p,steps*bs,.25,.8,None,.5,.15)
        ema=[p.detach().clone() for p in fts.parameters()]
        stats=[]
        t=time.time()
        for it in range(1,steps+1):
            eta=min((it+10)/30,.1+.9*math.cos(math.pi*.5*it/steps)**2)
            for g,lr in zip(optimizer.param_groups,lrs):g['lr']=lr*eta
            st=bw(*(d[(it-1)*bs:it*bs] for d in draws),torch.tensor(min(it/steps,.7)))
            stats.append(st.clone())
            torch.nn.utils.clip_grad_norm_(fts.parameters(),.6)
            optimizer.step()
            with torch.no_grad():torch._foreach_lerp_(ema,[p.detach() for p in fts.parameters()],max(.04,1./it))
            if it==1 or it%100==0 or it==steps:
                print(time.ctime(),name,it,round(time.time()-t,1),*[round(z,3) for z in torch.stack(stats).mean(0).tolist()],torch.cuda.mem_get_info())
                stats=[]
        with torch.no_grad():torch._foreach_copy_(list(fts.parameters()),ema)
        path=f'results/{name}/artifacts/{m}/k16'
        export_artifact(path,m,16,[SiteSpec('q',L,'q_end',f,f.groups)],notes=name)
        del bw,step,fts,optimizer,ema,f
        import gc
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__' and sys.argv[1]=='fit':
    experiment(sys.argv[2:] or ['qlin','qnl','qgate'])
