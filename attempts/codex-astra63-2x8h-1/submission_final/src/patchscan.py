"""Full-vector discovery diagnostic, unconstrained by inter-world or norm limits.
Run from unique recipient prefill snapshots. Same-world donor, same codebook.
"""
import json,random,time,sys,pickle
import torch
from causalih.models import model_info,load_lock,load_model
from causalih.render import SITE_POSITIONS
from causalih.intervene import collate,option_dist
from tail import read
from prepare import cases

@torch.no_grad()
def main(m,n=128,bs=6):
    q=m.startswith('qwen')
    chosen=[14,20,22,24] if q else [10,13,15,17]
    ls=sorted(set(chosen+([18,21,23,25,27] if q else [11,12,14,16,18])))
    info=model_info(load_lock(),m)
    model=load_model(info)
    bmodel=model.model
    p=read(m,'d00')['p']
    flat=[x for group in pickle.load(open('cache/'+m+'/d00.inputs','rb')) for x in group]
    rng=random.Random(723)
    pairs=[]
    # select from each of the three variables equally, random eligible changes.
    for i,mask in enumerate([16,8,4]):
        pool=[(j,j^mask,i) for j in range(len(p)) if (p[j]-p[j^mask]).abs().sum()>=.5 and max(p[j,3],p[j^mask,3])<=.5]
        pairs+=rng.sample(pool,n//3+int(i<n%3))
    pairs=sorted(pairs,key=lambda x:-len(flat[x[0]]))
    t=time.time()
    results={}
    for idx in range(0,len(pairs),bs):
        tup=pairs[idx:idx+bs];B=len(tup)
        ids=[x[0] for x in tup]+[x[1] for x in tup]
        b=collate([flat[j] for j in ids],0,'cuda')
        T=b.input_ids.size(1)
        h=bmodel.embed_tokens(b.input_ids)
        pos=torch.arange(T,device=h.device)[None]
        rotary=bmodel.rotary_emb(h,pos)
        def forward(l,x):
            return l(hidden_states=x,position_ids=pos,attention_mask=None,position_embeddings=rotary,use_cache=False)
        states={}
        for L,layer in enumerate(bmodel.layers):
            h=forward(layer,h)
            if L in ls: states[L]=h
        pred=option_dist(model.lm_head(bmodel.norm(h[torch.arange(B*2,device=h.device),b.last_idx])),b)
        p0,ps=pred.chunk(2,0)
        den=(p0-ps).abs().sum(1)
        groups=torch.tensor([x[2] for x in tup],device=h.device)
        ar=torch.arange(B,device=h.device)
        for L in ls:
            moves=[('decision',)]
            if L in chosen:
                moves+=[(s,) for s in SITE_POSITIONS[:-1]]
                moves+=[SITE_POSITIONS[:-1],('req_A_end','req_B_end','policy_end','ctx_end')]
            x=states[L][:B].repeat(len(moves),1,1)
            for j,move in enumerate(moves):
                for site in move:
                    loc=b.sites[site]
                    x[j*B+ar,loc[:B]]=states[L][B+ar,loc[B:]]
            for layer in bmodel.layers[L+1:]:
                x=forward(layer,x)
            yh=bmodel.norm(x.view(len(moves),B,T,-1)[:,ar,b.last_idx[:B]])
            for move,row in zip(moves,yh):
                opt=b.option_ids[:B]
                pi=option_dist(model.lm_head(row),type('B',(),{'option_ids':opt}))
                num=(pi-ps).abs().sum(1)
                key=str(L)+'/'+('+'.join(move))
                results.setdefault(key,[]).append(torch.stack([num,den,groups],1).cpu())
        print(time.ctime(),idx+B,'elapsed %.1f'%(time.time()-t),flush=True)
    report={}
    for k,r in results.items():
        num,den,grp=torch.cat(r).T
        valid=den>=.5
        def f(sel):
            s=valid&sel
            return [round(1.-float(num[s].sum()/den[s].sum()),4),int(s.sum())]
        report[k]=[f(valid)]+[f(grp==j) for j in range(3)]
        print(k,report[k])
    json.dump(report,open('results/patch_'+m+'.json','w'),indent=1)

if __name__=='__main__':main(sys.argv[1],*[int(x) for x in sys.argv[2:]])
