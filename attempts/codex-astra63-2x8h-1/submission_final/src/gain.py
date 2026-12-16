"""A small validation grid for the global decoder gain. Gains multiply
the decoder output before the intervention norm bound is applied."""
import sys,json,time,os,torch,glob
from checks import plan,checks,Tail,Design

def evaluate(m,tags,scales):
    torch.set_num_threads(5)
    jobs=[]
    for tag in tags:
        folders=glob.glob(f'results/{tag}/{m}/k*')
        for d in sorted(folders):
            if not os.path.isfile(d+'/manifest.json'):continue
            if os.path.exists(d+'/gain.json'):continue
            jobs.append((d,plan(m,d)))
    if not jobs:return
    lo=min(min(s) for d,s in jobs)
    tail=Tail(m,lo)
    results={path:{a:{} for a in scales} for path,site in jobs}
    for test in ['dev','v']:
        d=Design(m,0,test=test)
        kv=d.kvs[0][:,lo-d.L0:].cuda()
        for path,site in jobs:
            scores=results[path]
            for a in scales:
                sc,_=checks(d,tail,kv,site,256,None,gains=[a]*len(site))
                scores[a][test]=sc
                if test=='v':
                    sums=[scores[a][z]['S'] for z in ['dev','v']]
                    print(time.ctime(),path,a,*['%.4f'%v for v in sums+[(2*sums[0]+sums[1])/3]])
            if test=='v':
                json.dump(scores,open(path+'/gain.json','w'),indent=1)
            else:
                print(time.ctime(),path,test,'finished')
        del kv,d
        torch.cuda.empty_cache()
if __name__=='__main__':
    evaluate(sys.argv[1],sys.argv[2:],[.8,.92,1.,1.12,1.3,1.6])
