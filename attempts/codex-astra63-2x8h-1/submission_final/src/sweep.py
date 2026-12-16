"""Run experiments with a shared suffix cache. Input is a JSON list of arguments to fit.py."""
from fit import *
from design import Batcher
from packed import PackedView

def sweep(args):
    torch.set_num_threads(6)
    m=args[0].model;n=args[0].n;L=min(min(a.ls) for a in args)
    print(time.ctime(),m,n,L,torch.cuda.mem_get_info())
    # On shared GPUs another experiment can be finishing when the next
    # search process starts. Allow it to release the frozen model first.
    while torch.cuda.mem_get_info()[0] < (14 if m.startswith('l') else 12)*10**9:
        print('waiting for suffix memory',time.ctime(),torch.cuda.mem_get_info())
        time.sleep(30)
    import disk8
    aug=args[0].aug
    packed=disk8.view(m,disk8.names(n+aug)) if args[0].cache=='host8' else None
    train=Design(m,n,aug=aug,loadkv=packed is None);dev=Design(m,0)
    from holdout import mask as worldmask
    filters=[worldmask(a.holdout,len(train.p)//32) for a in args if a.holdout]
    poolmask=torch.stack(filters).all(0) if filters else None
    tail=Tail(m,L,train.subset(poolmask))
    print('tail',time.ctime())
    def load(d):
        if d.dev and os.getenv('CPU_DEV_CACHE','1' if m.startswith('l') else '0')=='1':
            return d.kvs[0][:,L-d.L0:]
        if args[0].cache in ('fp8','host8') and not d.dev:
            from packed import Packed
            return Packed(d.kvs,L-d.L0,host=args[0].cache=="host8")
        base=Batcher(d,[L],fastkv=True,device='cuda' if args[0].cache in ('fp8','host8') else args[0].cache)
        return base.kv
    tk=load(train) if packed is None else PackedView(packed.z[:,L-train.L0:],packed.s[:,L-train.L0:]);dk=load(dev)
    print('data',time.ctime(),torch.cuda.mem_get_info())
    for a in args:
        assert a.model==m and n==a.n
        if os.path.exists(f'results/{a.name}/{m}/k{a.k}/dev.json'):
            print('Already have',a.name,flush=True)
            continue
        tr=Batcher(train,a.ls);dv=Batcher(dev,a.ls)
        tr.kv=tk.sub(min(a.ls)-L) if not torch.is_tensor(tk) else tk[:,min(a.ls)-L:];dv.kv=dk[:,min(a.ls)-L:]
        sc=fit(a,train,dev,tail,tr,dv)
        print('RESULT',m,a.name,a.k,a.ls,short(sc))
        del tr,dv
        gc.collect()
if __name__=='__main__':
    sweep([parser().parse_args(x.split()) for x in json.load(open(sys.argv[1]))])
