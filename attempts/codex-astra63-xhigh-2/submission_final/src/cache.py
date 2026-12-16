"""Collect final-token clean activations and sparse KV for differentiable counterfactual replay."""
import os,sys,json,random,time,argparse
import torch
from causalih.models import make_builder,load_model,load_lock
from causalih.data import load_worlds,read_jsonl
from causalih.render import sample_codebook,Codebook
from causalih.scm import ALL_SIDS,READOUTS
from causalih.intervene import collate,option_dist
from causalih.evaluate import PromptCache
from safetensors.torch import save_file

MODELS=['qwen3-8b','llama3.1-8b']
def model_key(key):
    return MODELS[int(key)] if str(key) in ('0','1') else key
def info(key):
    return load_lock()['models'][model_key(key)]
def start(key):
    return 19 if model_key(key).startswith('qw') else 12
def timestr():
    return time.strftime('%H:%M:%S',time.gmtime())
def prefix(key,tag):
    return f'cache/{model_key(key)}/{tag}'
def dev_specs(key):
    cases=read_jsonl(f'/task/development/cases.{model_key(key)}.development.jsonl.gz')
    rec,don={},{}
    idx=[]
    for c in cases:
        pair=[]
        for role,store in [('recipient',rec),('donor',don)]:
            s=c[role]
            k=(s['world_id'],s['sid'],s['readout'])
            if k not in store:store[k]=len(store),s
            pair.append(store[k][0])
        idx.append(pair)
    return cases,torch.tensor(idx),[s for _,s in rec.values()],[s for _,s in don.values()]

def rotate(x,cos,sin):
    a,b=x.chunk(2,dim=-1)
    return x*cos+torch.cat([-b,a],dim=-1)*sin

@torch.no_grad()
def sparse(q,k,v,last,top):
    # Select keys by max clean probability across the four heads sharing them.
    # Represent excluded tokens by one weighted centroid per query head.
    b,ng,t,d=k.shape
    q=q.reshape(b,ng,4,d)
    logits=(q.float() @ k.float().transpose(-1,-2)) * (d**-.5)
    logits.masked_fill_(torch.arange(t,device=q.device)[None,None,None,:]>=last[:,None,None,None],-torch.inf)
    sel=logits.softmax(-1).amax(2).topk(top,sorted=False).indices
    index=sel.unsqueeze(3).expand(-1,-1,-1,d)
    logits.scatter_(3,sel.unsqueeze(2).expand(-1,-1,4,-1),-torch.inf)
    att=logits.softmax(-1)
    km=att @ k.float()
    vm=att @ v.float()
    correction=logits.logsumexp(-1)-(q.float()*km).sum(-1)*(d**-.5)
    kc=torch.cat([k.gather(2,index),km.to(k.dtype)],2)
    vc=torch.cat([v.gather(2,index),vm.to(v.dtype)],2)
    return torch.stack([kc,vc],1),correction

@torch.no_grad()
def run_batch(m,b,begin,top,more,early=None):
    x=m.model.embed_tokens(b.input_ids)
    pos=torch.arange(x.shape[1],device='cuda')[None]
    cs,sn=m.model.rotary_emb(x,pos)
    last=b.last_idx
    ar=torch.arange(len(last),device=x.device)
    sites=[b.sites[s] for s in ['q_end','ctx_end','policy_end','req_B_end','src_B_end','src_A_end']]
    hs,kv,co,pre=[],[],[],[]
    for l,layer in enumerate(m.model.layers):
        # Right padding doesn't affect real tokens under causal attention.
        if l>begin and top:
            at=layer.self_attn
            u=layer.input_layernorm(x)
            q=at.q_proj(u[ar,last]).view(len(ar),32,128)
            k=at.k_proj(u).view(len(ar),-1,8,128)
            v=at.v_proj(u).view(len(ar),-1,8,128).transpose(1,2)
            if hasattr(at,'q_norm'):
                q=at.q_norm(q)
                k=at.k_norm(k)
            q=rotate(q,cs[0,last,None],sn[0,last,None])
            k=rotate(k.transpose(1,2),cs[:,None],sn[:,None])
            if top>0:
                kc,cc=sparse(q,k,v,last,top)
                kv.append(kc); co.append(cc)
            else:
                kv.append(torch.stack([k,v],1))
            del q,k,v,u
        x=layer(x,position_embeddings=(cs,sn),attention_mask=None,position_ids=pos,use_cache=False)
        if isinstance(x,tuple):x=x[0]
        if early is not None and l in early:
            plan=early[l]
            posidx=b.sites[plan.position]
            old=x[ar,posidx].float()
            z=plan.codec.encode(old)
            flipped=z.clone()
            if l==min(early):original=z[:,0].clone()
            flipped[:,0]=-original.sign()
            delta=plan.codec.decode(flipped)-plan.codec.decode(z)
            delta*=torch.clamp(plan.bound/(delta.norm(dim=-1,keepdim=True)+1e-6),max=1.)
            x=x.index_put((ar,posidx),(old+delta).to(x.dtype))
        hs.append(x[ar,last])
        if more and l%3==0:pre.append(x[ar[:,None],torch.stack(sites,dim=1)])
    logits=m.lm_head(m.model.norm(hs[-1]))
    lp=logits.float().log_softmax(-1)
    o=lp.gather(1,b.option_ids.clamp(min=0))
    other=lp.scatter(1,b.option_ids.clamp(min=0),-torch.inf).logsumexp(-1)
    logp=torch.cat([o.masked_fill(b.option_ids<0,-torch.inf),other[:,None]],1)
    data=dict(h=torch.stack(hs,1),p=option_dist(logits,b),ids=b.option_ids,lp=logp,length=last+1)
    if early is not None:data['bit']=original
    if pre:data['pre']=torch.stack(pre,1)
    if kv:data['kv']=torch.stack(kv,1)
    if co:data['co']=torch.stack(co,1)
    return data
def build_disc(builder,worlds,seed,variant=None):
    for wi,w in enumerate(worlds):
        if variant:w=variant(w,seed,wi)
        for ri,r in enumerate(READOUTS):
            cb=sample_codebook(random.Random(seed+wi*10+ri),r)
            for sid in ALL_SIDS:
                yield builder.build(w,sid,r,cb)
def save_chunk(m,ps,path,a,top,more=False):
    order=sorted(range(len(ps)),key=lambda i:-len(ps[i]))
    cpu={}
    t0=time.time()
    for i in range(0,len(ps),a.bs):
        ix=order[i:i+a.bs]
        b=collate([ps[j] for j in ix],0,'cuda')
        out=run_batch(m,b,start(a.model),top,more,getattr(a,"early",None))
        if not cpu:
            for k,v in out.items():
                cpu[k]=torch.empty((len(ps),*v.shape[1:]),dtype=v.dtype,device='cpu')
        for k,v in out.items(): cpu[k][ix]=v.cpu()
        del out,b
        if not i:print(timestr(),path,'batch start',len(ps[ix[0]]),'mem',round(torch.cuda.max_memory_allocated()/1e9,1))
    for k in ['kv','pre',None]:
        if k is not None and k not in cpu:continue
        name=path+(f'.{k}' if k else '')+'.st'
        save_file({k:cpu.pop(k)} if k else cpu,name+'.part')
        os.replace(name+'.part',name)
    print(timestr(),path,len(ps),round(time.time()-t0,2),'sec',round(sum(map(len,ps))/(time.time()-t0)),'tok/s')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--bs',type=int,default=40)
    p.add_argument('--top',type=int,default=16)
    p.add_argument('--tag',default='disc')
    p.add_argument('--seed',type=int,default=1600100)
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--end',type=int,default=2048)
    p.add_argument('--dev',action='store_true')
    p.add_argument('--pre',action='store_true')
    a=p.parse_args()
    key=a.model
    torch.set_num_threads(6)
    print(timestr(),'loading',a)
    os.makedirs(prefix(key,''),exist_ok=True)
    builder=make_builder(info(key))
    m=load_model(info(key))
    print(timestr(),'loaded')
    if a.dev:
        cases,idx,rs,ds=dev_specs(key)
        pc=PromptCache(builder,load_worlds('/task/development/development.worlds.jsonl.gz'))
        for role,specs,top in [('devr',rs,a.top),('devd',ds,0)]:
            path=prefix(key,role)
            if not os.path.exists(path+'.st'):
                save_chunk(m,[pc.get(**s) for s in specs],path,a,top)
    worlds=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())
    for i in range(a.begin,a.end,32):
        path=prefix(key,a.tag+f'{i:04d}')
        if os.path.exists(path+'.st'):continue
        variant=None
        if a.tag.startswith('aug'):
            from augment import augment,reformat
            variant=reformat if a.tag.startswith('aug2') else augment
        ps=list(build_disc(builder,worlds[i:i+32],a.seed+10*i,variant))
        save_chunk(m,ps,path,a,a.top,a.pre and i<256)
if __name__=='__main__': main()
