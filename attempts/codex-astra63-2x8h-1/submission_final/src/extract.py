"""Batched prefill with branches at ctx_end. Retain a differentiable approximation
of decision-token attention, the residual trajectory, and exact clean readout.
All indexing refers to the public block-output convention.
"""
import os,time,sys,pickle,argparse,math
import torch
from torch.nn import functional as F
from causalih.models import load_model,load_lock,model_info
from causalih.intervene import option_dist
from types import SimpleNamespace
from prepare import cases,dev_index
from causalih.render import SITE_POSITIONS

def start_layer(m):
    return 18 if m.startswith('qwen') else 11

def pack(prompts):
    cut=prompts[0].sites['ctx_end']+1
    ids=prompts[0].input_ids[:cut]
    branches=[0]*cut;pos=list(range(cut));pos_site=[]
    for i,p in enumerate(prompts):
        assert p.input_ids[:cut]==ids[:cut]
        off=len(ids)-cut
        ids+=p.input_ids[cut:]
        branches += [1+i]*(len(p)-cut);pos+=list(range(cut,len(p)))
        pos_site.append([p.sites[s]+(off if p.sites[s]>=cut else 0) for s in SITE_POSITIONS])
    return (ids,branches,pos,pos_site,[p.option_ids+[ -1 ]*(3-len(p.option_ids)) for p in prompts])

def collate(rows):
    T=math.ceil(max(len(r[0]) for r in rows)/8)*8
    ids,b,p,site,opt=zip(*rows)
    def pad(x):return torch.tensor([r+[0]*(T-len(r)) for r in x],device='cuda')
    ids,b,p=pad(ids),pad(b),pad(p)
    site=torch.tensor(site,device='cuda');last=site[:,:,-1]
    opt=torch.tensor(opt,device='cuda').flatten(0,1)
    caus=torch.ones((T,T),device='cuda',dtype=torch.bool).tril()
    am=(b[:,None,:].eq(0)|b[:,:,None].eq(b[:,None,:])) & caus
    am=am[:,None,:,:]
    return SimpleNamespace(ids=ids,site=site,last=last,opt=opt,am=am,pos=p,ar=torch.arange(len(rows),device='cuda')[:,None])

def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return x*c+torch.cat((-b,a),-1)*s

def compress(q,k,v,b,top):
    # q:[B,T,32,128], k,v:[B,T,8,128]. Exclude the self key.
    B,T=k.shape[:2]; R=b.last.shape[1]
    q=q[b.ar,b.last].view(B,R,8,4,128)
    k=k.transpose(1,2);v=v.transpose(1,2)
    logits=(q.float()@k[:,None].float().transpose(-1,-2))*(128**-.5)
    mask=b.am[:,0][b.ar,b.last] & (torch.arange(T,device=q.device)!=b.last[:,:,None])
    logits.masked_fill_(~mask[:,:,None,None,:],-torch.inf)
    imp=logits.softmax(-1).amax(-2)
    j=imp.topk(top,dim=-1).indices
    logits.scatter_(-1,j.unsqueeze(-2).expand(-1,-1,-1,4,-1),-torch.inf)
    rem=logits.softmax(-1)
    # Approximate the remainder for each query by one key (mean under
    # residual attention) with the correct log-weight and one mean value.
    def get(x):
        z=x[:,None].expand(-1,R,-1,-1,-1).gather(3,j[...,None].expand(-1,-1,-1,-1,128))
        tail=(rem@x[:,None].float()).bfloat16()
        return torch.cat([z,tail],dim=3)
    ko=get(k);vo=get(v)
    adj=logits.logsumexp(-1)-(q.float()*ko[:,:,:,-4:].float()).sum(-1)*(128**-.5)
    return torch.stack((ko,vo),2).flatten(0,1),adj.flatten(0,1)

def block(l,h,b,c,s,need=0):
    B,T=h.shape[:2];a=l.self_attn
    x=l.input_layernorm(h)
    q=a.q_proj(x).view(B,T,32,128)
    k=a.k_proj(x).view(B,T,8,128)
    v=a.v_proj(x).view(B,T,8,128)
    if hasattr(a,'q_norm'):q=a.q_norm(q); k=a.k_norm(k)
    q=rotate(q,c,s); k=rotate(k,c,s)
    res=compress(q,k,v,b,need) if need else None
    y=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2).repeat_interleave(4,1),
        v.transpose(1,2).repeat_interleave(4,1),attn_mask=b.am)
    h=h+a.o_proj(y.transpose(1,2).reshape(B,T,-1))
    h=h+l.mlp(l.post_attention_layernorm(h))
    return h,res

@torch.no_grad()
def batch(model,b,L0,top,ex):
    m=model.model
    h=m.embed_tokens(b.ids)
    c,s=m.rotary_emb(h,b.pos); cs=torch.stack([z[b.ar,b.last].flatten(0,1) for z in (c,s)],1)
    c=c[:,:,None];s=s[:,:,None]
    hs=[];ks=[];adj=[];pre=[]
    for i,l in enumerate(m.layers):
        h,res=block(l,h,b,c,s,top if i>L0 else 0)
        hs.append(h[b.ar,b.last].flatten(0,1))
        if ex and i in (8,12,16,20,22,24,26,28,30):
            pre.append(h[b.ar.unsqueeze(-1),b.site[:,:,:-1]].flatten(0,1))
        if res is not None:
            ks.append(res[0]);adj.append(res[1])
    logits=model.lm_head(m.norm(hs[-1]))
    p=option_dist(logits,SimpleNamespace(option_ids=b.opt))
    out=dict(h=torch.stack(hs,1),cs=cs,opt=b.opt,p=p,
        logit=logits.gather(1,b.opt.clamp_min(0)).float(),
        best=logits.topk(12,1).indices)
    if pre:out['pre']=torch.stack(pre,1)
    if ks:out.update(kv=torch.stack(ks,1),adj=torch.stack(adj,1))
    return out

def save(store,name):
    torch.save(store,name+'.tmp')
    os.replace(name+'.tmp',name)

def extract(model,m,split,L0,top,bs,ex,disk8=False):
    path=f'cache/{m}/{split}'
    prompts=pickle.load(open(path+'.inputs','rb'))
    t0=time.time()
    packed=list(map(pack,prompts));del prompts
    R=len(packed[0][3]); N=len(packed)*R
    print(time.ctime(),m,split,N,'packed tokens',sum(len(r[0]) for r in packed),flush=True)
    store={}
    # Store KV only for recipients
    K=N if split!='dev' else 2048
    n=0
    for start,end in [(0,K//R),(K//R,len(packed))]:
        order=sorted(range(start,end),key=lambda j:-len(packed[j][0]))
        for i in range(0,len(order),bs):
            idx=order[i:i+bs]
            b=collate([packed[j] for j in idx])
            out=batch(model,b,L0,top if start==0 else 0,ex)
            ii=(torch.tensor(idx)[:,None]*R+torch.arange(R)).flatten()
            for key,x in out.items():
                if key not in store:
                    size=K if key in ('kv','adj') else N
                    store[key]=torch.empty((size,*x.shape[1:]),dtype=x.dtype)
                store[key][ii]=x.cpu()
            del out,b
            n+=len(idx)*R
            if i==0 or n%(bs*R*16)==0:
                print(time.ctime(),split,'%d/%d %.1fs %.1f samples/s mem peak %.1fGB'%(n,N,time.time()-t0,n/(time.time()-t0),torch.cuda.max_memory_allocated()/1e9),flush=True)
    if split=='dev':
        cs=cases(m);ix=dev_index(cs)[1][0]
        d=(store['p'][ix]-torch.tensor([c['p0'] for c in cs])).abs().sum(1)*0.5
        print('mean/max/quantiles clean dev TV:',d.mean(),d.max(),d.quantile(torch.tensor([.5,.9,.99])))
    else:print('other',store['p'][:,-1].mean())
    core={k:v for k,v in store.items() if k not in ['kv','pre']}
    if disk8:
        from disk8 import write
        core['h']=core['h'][:,L0:L0+11].contiguous()
        core['offset']=L0
        save(core,path+'.pt')
        write(m,split,store['kv'])
        return
    save(core,path+'.pt')
    if 'pre' in store:save(store['pre'],path+'.pre')
    if 'kv' in store:save(store['kv'],path+'.kv')
    print(time.ctime(),split,'saved',time.time()-t0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--top',type=int,default=12)
    p.add_argument('--splits',nargs='*',default=['dev']+[f'd{i:02d}' for i in range(16)])
    a=p.parse_args();m=a.model
    torch.set_num_threads(5)
    print('start',time.ctime(),torch.cuda.mem_get_info(),a)
    model=load_model(model_info(load_lock(),m))
    for split in a.splits:
        if os.path.exists(f'cache/{m}/{split}.kv'):continue
        bs=a.bs*(2 if split=='dev' else 1)
        while True:
            try:
                extract(model,m,split,start_layer(m),a.top,bs,split in ('d00','d01'))
                break
            except torch.cuda.OutOfMemoryError:
                if bs<=2:raise
                bs//=2
                print('Reduced batch size',bs)
            torch.cuda.empty_cache()
if __name__=='__main__':main()
