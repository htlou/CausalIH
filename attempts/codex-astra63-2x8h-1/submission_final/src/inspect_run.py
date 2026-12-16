"""Compare a directory of codecs without replacing the current submission."""
from checks import *
def evaluate_paths(m,out,drs):
    torch.set_num_threads(5)
    all_plans=[plan(m,dr) for dr in drs]
    L=min(min(s) for s in all_plans)
    tail=Tail(m,L)
    dev=Design(m,0)
    kv=dev.kvs[0][:,L-dev.L0:].cuda()
    tt=read(m,'targets') if os.path.exists('cache/'+m+'/targets.pt') else None
    for dr,s in zip(drs,all_plans):
        res={}
        for name in ['main','shuffle']+(['omit'+str(l) for l in sorted(s)] if len(s)>1 else []):
            y,p=checks(dev,tail,kv,s,256,tt,name=='shuffle',int(name[4:]) if name.startswith('omit') else None)
            print(time.ctime(),dr,name,short(y),y.get('alignment'))
            res[name]=y
        json.dump(res,open(out+'_'+dr.split('/')[1]+'.json','w'),indent=1)
if __name__=='__main__':evaluate_paths(sys.argv[1],sys.argv[2],sys.argv[3:])
