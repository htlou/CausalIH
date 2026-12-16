"""Screen saved artifacts on independent prompt presentations of development pairs."""
from checks import *
import glob
def score(m,paths,test='v'):
    torch.set_num_threads(6)
    runs=[]
    for pat in paths:
        tags=glob.glob(f'results/{pat}/{m}/k*')
        for name in sorted(tags):
            if os.path.exists(name+'/manifest.json') and not os.path.exists(name+f'/{test}.json'):
                ls=[s['layer'] for s in json.load(open(name+'/manifest.json'))['sites']]
                if min(ls)>= (18 if m.startswith('q') else 11):
                    runs.append((name,ls))
    if not runs:return
    L=min(min(ls) for name,ls in runs)
    tail=Tail(m,L);dev=Design(m,0,test=test)
    kv=dev.kvs[0][:,L-dev.L0:].cuda()
    print(time.ctime(),m,len(runs),test)
    for dr,ls in runs:
        if os.path.exists(dr+f'/{test}.json'):continue
        s=plan(m,dr)
        sc,p=checks(dev,tail,kv,s,256,None)
        print(time.ctime(),dr,short(sc))
        np.save(dr+'/'+test+'.npy',p.numpy())
        json.dump(sc,open(dr+'/'+test+'.json','w'),indent=1)
if __name__=='__main__':score(sys.argv[1],sys.argv[2:])
