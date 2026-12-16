"""Counterbalance the held-out fields to separate transfer from varying
difficulty. The two fits use disjoint halves of the discovery worlds. Assign
each public pair to both fits and compare performance with/without exposure.
"""
import os,sys,json,numpy as np
from prepare import cases
from causalih.data import load_worlds
from causalih.evaluate import score_artifact
from paired import resampler
from design import short

folds={'tpl':('template_family','T2,T3','T1,T4'),
       'dom':('domain','database,file_management,calendar','shopping,enterprise_docs,email')}

def complement(s):
    for _,(field,a,b) in folds.items():
        s=s.replace(field+'='+a,field+'='+b)
    return s

def build(letter):
    get=lambda r:json.load(open(f'results/{r}_{letter}.json'))
    def save(r,cmds):
        json.dump(cmds,open(f'results/{r}_{letter}.json','w'),indent=1)
    # Commands in each group share a common discovery-only vocabulary subset
    # for approximate training. Both directions use the same number of steps.
    orig=[c.replace(' general',' standard').replace('--aug 32','--aug 0') for c in get('general') if c.split()[1].endswith('nl')]
    save('standard',orig)
    rev=[complement(c.replace(' fold',' counter')) for c in get('fold')]
    rev+=[complement(c.replace(' standard',' mirror')) for c in orig]
    save('counter',rev)
    save('fresh',[complement(c.replace(' general',' fresh')) for c in get('general')])

def load(tag,m):
    return np.load(f'results/{tag}/{m}/k16/p.npy')
def analyze(m):
    cs=cases(m)
    ws=load_worlds('/task/development/development.worlds.jsonl.gz')
    runs=[('short-linear','fold','counter','lin'),('short-MLP','fold','counter','nl'),
          ('MLP','standard','mirror','nl'),('aug-MLP','general','fresh','nl'),
          ('aug-linear','general','fresh','lin'),('aug-residual','general','fresh','res')]
    for key,(field,a,b) in folds.items():
        target={w:x[field] in a.split(',') for w,x in ws.items()}
        assert not any(target[w]==(x[field] in b.split(',')) for w,x in ws.items())
        r,d=(np.array([target[c[part]['world_id']] for c in cs]) for part in ['recipient','donor'])
        for label,sel in [('same-half',r==d),('cross-half',r!=d)]:
            s=[c for i,c in enumerate(cs) if sel[i]]
            boot=resampler(s,1000)
            outputs={}
            for name,first,second,tag in runs:
                try:
                    p,q=[load(t+key+tag,m) for t in [first,second]]
                except FileNotFoundError:continue
                # First fit excludes a, second excludes b. If the recipient
                # is in a, use q for seen recipient, p for unseen recipient.
                pi=np.where(r[:,None],q,p)[sel]
                po=np.where(r[:,None],p,q)[sel]
                si=score_artifact(s,pi);so=score_artifact(s,po)
                u,v=boot(pi),boot(po)
                assert abs(si['S']-u[0])<.000001 and abs(so['S']-v[0])<.000001
                ci=np.quantile(v-u,[.025,.975])
                print(m,key,label,len(s),len(si['cells']),name,'%.4f -> %.4f diff %.4f [%.4f,%.4f]'%(u[0],v[0],v[0]-u[0],*ci))
                outputs[name]=(u,v)
            for run,compare in [('aug-MLP','MLP'),('short-MLP','short-linear')]:
                if run in outputs and compare in outputs:
                    for j in [0,1]:
                        diff=outputs[run][j]-outputs[compare][j]
                        print('paired',run,compare,j,'%.4f [%.4f,%.4f]'%(diff[0],*np.quantile(diff,[.025,.975])))
if __name__=='__main__':
    if len(sys.argv)==1:
        for letter in 'ql':build(letter)
    else:analyze(sys.argv[1])
