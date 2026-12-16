"""Bootstrap artifact: small discovery-set difference-of-means projections."""
import sys,os,random,time,torch
from causalih.train import TrainContext,SiteSpec,FixedLinearCodec,export_artifact
from causalih.scm import READOUTS,ALL_SIDS
from causalih.render import sample_codebook
from causalih.intervene import capture,collate
torch.set_num_threads(4)
for m in sys.argv[1:]:
    L=23 if m.startswith('qwen') else 18
    ctx=TrainContext.create(m,'/task/discovery/discovery.worlds.jsonl.gz')
    rng=random.Random(100)
    acts=[]
    for i,w in enumerate(list(ctx.worlds.values())[:40]):
        r=READOUTS[i%4]; cb=sample_codebook(rng,r)
        b=collate([ctx.builder.build(w,s,r,cb) for s in ALL_SIDS],ctx.builder.tok.pad_token_id,'cuda')
        acts.append(capture(ctx.model,b,[(L,'decision')])[(L,'decision')])
        if i%10==0: print(m,i,torch.cuda.mem_get_info())
    a=torch.stack(acts).view(-1,2,2,2,4096)
    E=torch.stack([-a.mean(tuple(j for j in range(4) if j!=i)).diff(dim=0)[0] for i in (1,2,3)])
    E=torch.linalg.qr(E.T)[0].T.contiguous().cpu()
    for k in (4,16,64,256):
        sp=SiteSpec('d',L,'decision',FixedLinearCodec(E,E.T),{'H':[0],'P_A':[1],'P_B':[2]})
        export_artifact(f'submission/artifacts/{m}/k{k}',m,k,[sp],notes='Initial projection on three within-world difference-of-means directions.')
    del ctx,acts,a,b
    torch.cuda.empty_cache()
