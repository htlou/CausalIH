"""Accuracy of the first signed latent for each variable on unique action donors.
Positive means A has precedence or the given request is permitted. This is
a readout of the sign convention used in the auxiliary loss, without refitting.
"""
import torch,os,sys,json,glob
from prepare import cases,dev_index
from causalih.models import model_info,load_lock
from causalih.scm import ALL_SIDS,VARIABLES
from causalih.validate import load_and_validate
from causalih.codec import build_codecs
from probe import states
from tail import read
def inspect(m,paths,test='dev'):
    h=read(m,test)['h']
    spec,idx=dev_index(cases(m))
    ix=torch.tensor(sorted(set(idx[1])))
    truth=states()[[ALL_SIDS.index(spec[j]['sid']) for j in ix]]
    for directory in paths:
        for loc in (glob.glob('results/'+directory+'/'+m+'/k*') if '/' not in directory else [directory]):
            if not os.path.isfile(loc+'/manifest.json'):continue
            k=json.load(open(loc+'/manifest.json'))['budget']
            if k not in [4,16,64,256]:continue
            man,ts,_=load_and_validate(loc,model_info(load_lock(),m),m,k)
            enc=build_codecs(man,ts)
            site={p['name']:p for p in man['sites']}
            ys=[]
            latents={}
            for v in VARIABLES:
                key=min(man['groups'][v],key=lambda e:site[e['site']]['layer'])
                pos=site[key['site']]
                if key['site'] not in latents:
                    latents[key['site']]=enc[pos['codec']].encode(h[ix,pos['layer']].float())
                ys.append(latents[key['site']][:,key['dims'][0]])
            z=torch.stack(ys,1)
            print(loc,test,len(ix),'sign',*['%.3f'%a for a in (z.sign()==truth).float().mean(0)])
if __name__=='__main__':
    torch.set_num_threads(4)
    for test in ['dev','v']:inspect(sys.argv[1],sys.argv[2:],test)
