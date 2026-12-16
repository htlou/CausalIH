"""Measure pre-question activation edits on development for authority changes.

The prompt up to req_B_end is invariant to the readout and answer mapping, so one
clean prefix suffices for all recipients, donors and targets with the same state.
"""
from authority import *
from causalih.evaluate import _batches,resolve_plans
from causalih.validate import load_and_validate
from cache import dev_specs
from branch import spec
from torch.nn.functional import cosine_similarity

@torch.no_grad()
def collect(key,names):
    torch.set_num_threads(4)
    b=make_builder(info(key))
    m=load_model(info(key))
    cases,_,_,_=dev_specs(key)
    cases=[c for c in cases if 'H' in c['vars'] and c['label']=='change']
    ws=read_jsonl('/task/development/development.worlds.jsonl.gz')
    ix={}
    ps=[]
    rng=random.Random(897)
    for w in ws:
        for sid in ALL_SIDS:
            ix[w['world_id'],sid]=len(ps)
            x=b.build(w,sid,'action',sample_codebook(rng,'action'))
            del x.input_ids[x.sites[POS]+1:]
            ps.append(x)
    get=lambda role:torch.tensor([ix[c[role]['world_id'],c[role]['sid']] for c in cases],device='cuda')
    rid,did=get('recipient'),get('donor')
    tid=torch.tensor([ix[c['recipient']['world_id'],c['target_sid']] for c in cases],device='cuda')
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans={}
    for name in names:
        man,t=spec(key,name)
        plans[name]=resolve_plans(man,t,bounds,'cuda')[0]
    locs=sorted({(p.layer,p.position) for curr in plans.values() for p in curr})
    hs={loc:torch.empty(len(ps),4096,device='cuda') for loc in locs}
    print(timestr(),'capturing shared prefixes',locs)
    for sub in _batches(ps,list(map(len,ps)),24000,48):
        cap=capture(m,collate([ps[i] for i in sub],0,'cuda'),locs)
        for loc in locs:hs[loc][sub]=cap[loc]
    gold=1.-2.*(torch.arange(len(ps),device='cuda')//4%2)
    def scalar(x):return x.float().mean().item()
    for name,curr in plans.items():
        signs={}
        stats={}
        print(timestr(),name)
        for p in curr:
            signs[p.layer]=p.codec.encode(hs[p.layer,p.position])[:,0]
            stats[p.layer]=dict(accuracy=scalar(signs[p.layer]*gold>0),unsaturated=scalar(signs[p.layer].abs()<.999))
        stats['agree']=scalar(torch.stack([s.sign() for s in signs.values()]).abs().gt(0).all(0)&torch.stack([s.sign() for s in signs.values()]).std(0,correction=0).eq(0))
        def run(recipients,donors):
            batch=collate([ps[i] for i in recipients.tolist()],0,'cuda')
            h=m.model.embed_tokens(batch.input_ids)
            ar=torch.arange(len(h),device='cuda')
            end=batch.sites[POS]
            pos=torch.arange(h.size(1),device='cuda')[None]
            rope=m.model.rotary_emb(h,pos)
            bylayer={plan.layer:plan for plan in curr}
            edits={}
            for l,layer in enumerate(m.model.layers):
                h=layer(h,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
                if isinstance(h,tuple):h=h[0]
                if l in bylayer:
                    x=h[ar,end].float()
                    plan=bylayer[l]
                    z=plan.codec.encode(x)
                    swapped=z.clone()
                    swapped[:,0]=signs[l][donors]
                    delta=plan.codec.decode(swapped)-plan.codec.decode(z)
                    delta*=torch.clamp(plan.bound/(delta.norm(dim=-1,keepdim=True)+1.e-6),max=1.)
                    edits[l]=delta
                    h=h.index_put((ar,end),(x+delta).to(h.dtype))
                    if l==max(bylayer):break
            return edits
        out={p.layer:torch.zeros(len(cases),4096,device='cuda') for p in curr}
        prompts=[ps[i] for i in rid.tolist()]
        for sub in _batches(prompts,list(map(len,prompts)),24000,48):
            edits=run(rid[sub],did[sub])
            for l in out:out[l][sub]=edits[l]
        for p in curr:
            l=p.layer
            ref=hs[l,POS]
            goal=ref[tid]-ref[rid]
            delta=out[l]
            n=delta.norm(dim=1)
            for what,subset in [('H',torch.tensor([len(c['vars'])==1 for c in cases],device='cuda')),('all',torch.ones_like(rid,dtype=torch.bool))]:
                length=goal.norm(dim=1)
                valid=subset&(length>1.e-6)
                ratio=n[valid]/length[valid]
                stats[l][what]=dict(n=int(valid.sum()),nonzero=scalar(n[valid]>1.e-5),
                    cos=scalar(cosine_similarity(delta[valid],goal[valid])),median_ratio=ratio.median().item(),
                    mean_ratio=scalar(ratio),mean_bound_fraction=scalar(n[valid]/p.bound))
        print(timestr(),stats)
        json.dump(stats,open(f'runs/pre_stats_{key}_{name}.json','w'),indent=2)
if __name__=='__main__':
    collect(sys.argv[1],sys.argv[2:])
