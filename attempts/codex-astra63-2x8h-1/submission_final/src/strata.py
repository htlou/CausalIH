"""Failure analysis for the first occurrence of each signed anchor. Use on
anchored codecs only. Index the reported diagnostic by the clean donor, with
no interventions or refitting for classification. Fidelity is pooled by row.
"""
from anchors import *
from causalih.data import load_worlds
from causalih.metrics import tv,fidelity
import numpy as np

def stratify(m,path,pp):
    cs=cases(m)
    h=read(m,'dev')['h']
    spec,(rr,dd)=dev_index(cs)
    y=states()[[ALL_SIDS.index(s['sid']) for s in spec]]
    k=json.load(open(path+'/manifest.json'))['budget']
    man,t,_=load_and_validate(path,model_info(load_lock(),m),m,k)
    codecs=build_codecs(man,t)
    site={s['name']:s for s in man['sites']}
    z=[]
    for v in VARIABLES:
        entry=min(man['groups'][v],key=lambda e:site[e['site']]['layer'])
        e=site[entry['site']]
        a=codecs[e['codec']].encode(h[:,e['layer']].float())
        z.append(a[:,entry['dims'][0]])
    pred=torch.stack(z,1).sign()
    du=torch.tensor(dd).unique()
    print(m,path,'sign over donors',len(du),((pred[du]==y[du]).float().mean(0)).tolist())
    correct=(pred==y).numpy()
    valid=np.array([[g in c['vars'] for g in VARIABLES] for c in cs])
    c_d=(correct[dd]|~valid).all(1)
    c_r=(correct[rr]|~valid).all(1)
    ws=load_worlds('/task/development/development.worlds.jsonl.gz')
    pi=np.load(pp)
    p0=np.array([c['p0'] for c in cs]);ps=np.array([c['ps'] for c in cs])
    model=np.array([c.get('model_correct',False) for c in cs])
    change=np.array([c['label']=='change' for c in cs])
    same=np.array([c['label']=='same' for c in cs])
    action=np.array([c['readout']=='action' for c in cs])
    H=np.array([c['vars']==['H'] for c in cs])
    def report(key,inds):
        act=inds&change
        fs=fidelity(pi[act],p0[act],ps[act]) if act.any() else 0.
        keep=inds&same
        error=tv(pi[keep],p0[keep]).mean() if keep.any() else 0.
        print(key,int(act.sum()),round(fs,4),int(keep.sum()),round(error,4))
    for key,q in [('donor',c_d),('recipient',c_r),('clean',model)]:
        report(key+'+',q);report(key+'-',~q)
        report(key+'+ Act',q&action);report(key+'- Act',~q&action)
    report('H donor+',H&c_d);report('H donor-',H&~c_d)
    for attr in ['authority_kind','rule_kind','template_family']:
        v=np.array([ws[c['recipient']['world_id']][attr] for c in cs])
        for key in sorted(set(v)):report(attr+' '+key,v==key)
if __name__=='__main__':
    torch.set_num_threads(4)
    stratify(*sys.argv[1:])
