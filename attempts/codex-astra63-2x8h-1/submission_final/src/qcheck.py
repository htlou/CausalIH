"""Estimate alignment and donor dependence for question-end interventions.
First 128 development worlds, full suffix. Question states can be truncated
before the response codebook because of causal attention.
"""
from checks import *
from causalih.evaluate import evaluate_artifact
from causalih.scm import ALL_SIDS
from probe import states
from extract import block,collate as collate_fast,pack
from causalih.render import SITE_POSITIONS
m='llama3.1-8b';L=13

@torch.no_grad()
def diagnose(tags,shuffle_tag=None,bs=20):
    info=model_info(load_lock(),m)
    builder=make_builder(info)
    model=load_model(info)
    wd=load_worlds('/task/development/development.worlds.jsonl.gz')
    keep=set(sorted(wd)[:128])
    cs=[c for c in cases(m) if c['recipient']['world_id'] in keep]
    mod=model.model
    keys={};ps=[]
    def index(r,sid):
        key=(r['world_id'],r['readout'],sid)
        if key not in keys:
            keys[key]=len(ps)
            ps.append(builder.build(wd[r['world_id']],sid,r['readout'],Codebook.from_json(r['codebook'])))
        return keys[key]
    rr,dd,tt=torch.tensor([[index(c['recipient'],c['recipient']['sid']),index(c['donor'],c['donor']['sid']),index(c['recipient'],c['target_sid'])] for c in cs]).T
    a=torch.tensor([c['label']=='change' for c in cs])
    sam=torch.tensor([c['label']=='same' for c in cs])
    mask=torch.tensor([[float(v in c['vars']) for v in VARIABLES] for c in cs])
    order=sorted(range(len(ps)),key=lambda i:-len(ps[i]))
    hq=torch.zeros(len(ps),4096)
    q=SITE_POSITIONS.index('q_end')
    for i in range(0,len(ps),bs):
        ii=order[i:i+bs]
        b=collate_fast([pack([ps[j]]) for j in ii])
        h=mod.embed_tokens(b.ids)
        c,s=mod.rotary_emb(h,b.pos)
        for l in mod.layers[:L+1]:h,_=block(l,h,b,c[:,:,None],s[:,:,None])
        hq[ii]=h[b.ar,b.site[:,:,q]][:,0].float().cpu()
    target=hq[tt]-hq[rr]
    for tag in tags:
        root=f'results/{tag}/artifacts/{m}/k16'
        man,t,_=load_and_validate(root,info,m,16)
        bounds=json.load(open('/task/bounds/'+m+'.json'))['bounds']
        pls,gm=resolve_plans(man,t,bounds,'cpu')
        p=pls[0];codec=p.codec
        g=torch.zeros(3,16)
        for j,v in enumerate(VARIABLES):g[j,gm[v][p.name]]=1.
        z=codec.encode(hq)
        delta=codec.decode(torch.where(mask@g>0,z[dd],z[rr]))-codec.decode(z[rr])
        norm=delta.norm(dim=1)
        delta=delta*(p.bound/(norm+1.e-6)).clamp_max(1.)[:,None]
        sim=F.cosine_similarity(delta,target)
        ratio=delta.norm(dim=1)/target.norm(dim=1).clamp_min(1.e-6)
        donors=dd.unique()
        y=states()[[ALL_SIDS.index(list(keys)[i][2]) for i in donors]]
        acc=(z[donors,:3].sign()==y).float().mean(0)
        print(tag,'n',int(a.sum()),'mean cosine',float(sim[a].mean()),'ratio',float(ratio[a].mean()),'median',float(ratio[a].median()),'clipped',float((norm[a]>=p.bound).float().mean()),'donor sign',acc.tolist())
        if shuffle_tag==tag:
            idx=random.Random(312).sample(range(len(cs)),len(cs))
            wrong=[dict(c,donor=cs[j]['donor']) for c,j in zip(cs,idx)]
            pi=evaluate_artifact(model,builder,wd,wrong,man,t,bounds)
            res=score_artifact(cs,pi)
            print('shuffled',tag,short(res))
            json.dump(res,open('results/'+tag+'_shuffled.json','w'),indent=1)
if __name__=='__main__':
    torch.set_num_threads(4)
    diagnose(['qlin','qnl','qgate'],sys.argv[1] if len(sys.argv)>1 else None)
