"""Sensitivity of each swapped group to each prompt variable, holding fixed
the donor world, question and response codebook. Public development only.
Inputs here are for diagnostics, never used for gradients.
"""
import sys,json,time,random,torch,numpy as np
from checks import checks,plan,load_worlds,Tail,Design,short,read
from causalih.metrics import tv
from causalih.render import sample_codebook
from causalih.scm import ALL_SIDS,VARIABLES
from causalih.models import model_info,load_model,load_lock,make_builder
from extract import start_layer,pack,collate,block,save
@torch.no_grad()
def prepare(m,bs=32):
    info=model_info(load_lock(),m)
    b=make_builder(info)
    world=load_worlds('/task/development/development.worlds.jsonl.gz')
    rng=random.Random(918854)
    rows=[];names=[]
    for key,w in world.items():
        cb=sample_codebook(rng,'action')
        rows.extend([pack([b.build(w,sid,'action',cb)]) for sid in ALL_SIDS])
        names.append(key)
    order=sorted(range(len(rows)),key=lambda i:-len(rows[i][0]))
    L=start_layer(m)
    states=torch.empty(len(rows),11,4096,dtype=torch.bfloat16)
    mod=load_model(info).model
    for j in range(0,len(rows),bs):
        ii=order[j:j+bs]
        x=collate([rows[i] for i in ii])
        h=mod.embed_tokens(x.ids)
        c,s=mod.rotary_emb(h,x.pos)
        for i,l in enumerate(mod.layers[:L+11]):
            h,_=block(l,h,x,c[:,:,None],s[:,:,None])
            if i>=L:states[ii,i-L]=h[x.ar,x.last][:,0].cpu()
        if j%(16*bs)==0:print(time.ctime(),m,j,len(rows))
    save((states,names),f'cache/{m}/panel.pt')
    print(time.ctime(),m,'saved')
@torch.no_grad()
def diagnostics(m,folders):
    table,names=read(m,'panel')
    byworld={w:i for i,w in enumerate(names)}
    d=Design(m,0);given=d.indices
    donors=torch.tensor([8*byworld[c['donor']['world_id']]+ALL_SIDS.index(c['donor']['sid']) for c in d.cases])
    which=np.array([(c['label']=='change') for c in d.cases])
    groups=np.array([VARIABLES.index(c['vars'][0]) if len(c['vars'])==1 else -1 for c in d.cases])
    sites=[plan(m,x) for x in folders]
    lo=min(min(v) for v in sites)
    tail=Tail(m,lo);kv=d.kvs[0][:,lo-d.L0:].cuda()
    for path,site in zip(folders,sites):
        d.indices=given
        sc,p0=checks(d,tail,kv,site,256,None)
        H=table[:,[l-d.L0 for l in sorted(site)]].cuda()
        pp=[]
        for swap in [0,4,2,1]:
            d.indices=(given[0],len(d.p)+(donors^swap),given[2],given[3])
            score,p=checks(d,tail,kv,site,256,None,extra=H)
            if not swap:s2=score
            pp.append(p.numpy().astype(float))
        print(time.ctime(),path,'original %.4f relettered %.4f'%(sc['S'],s2['S']))
        result={'original':sc['S'],'independent_code':s2['S'],'rows':{}}
        for g,name in enumerate(VARIABLES):
            test=which&(groups==g)
            # Each of these comparisons holds all but one factor fixed.
            means=[float(tv(pp[0],v)[test].mean()) for v in pp[1:]+[p0.numpy()]]
            result['rows'][name]=dict(n=int(test.sum()),tv=means)
            print('read',name,'n',test.sum(),'TV for H A B code',*['%.4f'%v for v in means])
        budget=json.load(open(path+'/manifest.json'))['budget']
        tag=(path.split('/')[1]+'_') if path.startswith('results/') else ''
        out=f'results/panel_{tag}{m}_k{budget}.json'
        json.dump(result,open(out,'w'),indent=2)
if __name__=='__main__':
    torch.set_num_threads(5)
    m=sys.argv[2]
    if sys.argv[1]=='prepare':prepare(m)
    elif sys.argv[1]=='test':diagnostics(m,sys.argv[3:] or [f'submission/artifacts/{m}/k{k}' for k in (4,16,64,256)])
