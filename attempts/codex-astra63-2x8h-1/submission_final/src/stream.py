"""Low device-memory version of extract.py. Evaluate a chunk of the dataset
through a few layers at a time and offload the intermediate states."""
from extract import *
import copy,gc

def stage(module):
    return copy.deepcopy(module).to('cuda',non_blocking=True)

@torch.no_grad()
def stream(model,m,split,L0,top,bs,ex,step,disk8=False):
    path=f'cache/{m}/{split}';t0=time.time()
    packed=list(map(pack,pickle.load(open(path+'.inputs','rb'))))
    R=len(packed[0][3]);N=len(packed)*R; K=N if split!='dev' else 2048
    print(time.ctime(),m,split,N,'packed tokens',sum(len(r[0]) for r in packed))
    batches=[]
    for start,end in [(0,K//R),(K//R,len(packed))]:
        order=sorted(range(start,end),key=lambda j:-len(packed[j][0]))
        batches += [order[i:i+bs] for i in range(0,len(order),bs)]
    states=[None]*len(batches)
    nl=len(model.model.layers)
    store={}
    rotary=model.model.rotary_emb.cuda()
    for begin in range(0,nl,step):
        end=min(begin+step,nl)
        embed=stage(model.model.embed_tokens) if begin==0 else None
        norm=stage(model.model.norm) if end==nl else None
        head=stage(model.lm_head) if end==nl else None
        layers=stage(model.model.layers[begin:end])
        for ib,idx in enumerate(batches):
            b=collate([packed[j] for j in idx])
            h=embed(b.ids) if begin==0 else states[ib].cuda()
            c,s=rotary(h,b.pos)
            out={}
            if begin==0:out['cs']=torch.stack([z[b.ar,b.last].flatten(0,1) for z in (c,s)],1)
            c=c[:,:,None];s=s[:,:,None]
            hs=[];ks=[];adj=[];pre=[]
            for i,l in enumerate(layers,begin):
                h,res=block(l,h,b,c,s,top if i>L0 and idx[0]*R<K else 0)
                hs.append(h[b.ar,b.last].flatten(0,1))
                if ex and i in (8,12,16,20,22,24,26,28,30):
                    pre.append(h[b.ar.unsqueeze(-1),b.site[:,:,:-1]].flatten(0,1))
                if res is not None:
                    ks.append(res[0]);adj.append(res[1])
            del l
            states[ib]=None if end==nl else h.cpu()
            if end==nl:
                logits=head(norm(hs[-1]));p=option_dist(logits,SimpleNamespace(option_ids=b.opt))
                out.update(opt=b.opt,p=p,logit=logits.gather(1,b.opt.clamp_min(0)).float(),best=logits.topk(12,1).indices)
            out.update(h=torch.stack(hs,1))
            if pre:out['pre']=torch.stack(pre,1)
            if ks:out.update(kv=torch.stack(ks,1),adj=torch.stack(adj,1))
            ii=(torch.tensor(idx)[:,None]*R+torch.arange(R)).flatten()
            for key,x in out.items():
                kv=key in ('kv','adj')
                depth=nl-L0-1 if kv else (9 if key=='pre' else nl if key=='h' else 0)
                off=max(0,begin-L0-1) if kv else (sum(i<begin for i in (8,12,16,20,22,24,26,28,30)) if key=='pre' else begin)
                if key not in store:
                    shape=(depth,*x.shape[2:]) if depth else x.shape[1:]
                    store[key]=torch.empty((K if kv else N,*shape),dtype=x.dtype)
                if depth:store[key][ii,off:off+x.shape[1]]=x.cpu()
                else:store[key][ii]=x.cpu()
            del out,b,h,ks,adj,hs,pre,x,res
        del embed,norm,head,layers
        print(time.ctime(),split,'L%d %.1fs peak%.2fGB'%(end,time.time()-t0,torch.cuda.max_memory_allocated()/1e9))
    if split=='dev':
        cs=cases(m);ix=dev_index(cs)[1][0]
        d=(store['p'][ix]-torch.tensor([c['p0'] for c in cs])).abs().sum(1)*0.5
        print('mean/max/quantiles clean dev TV:',d.mean(),d.max(),d.quantile(torch.tensor([.5,.9,.99])))
    else:print('other',store['p'][:,-1].mean())
    core={k:v for k,v in store.items() if k not in ['kv','pre']}
    if disk8:
        from disk8 import write
        core['h']=core['h'][:,L0:L0+11].contiguous()
        core['offset']=L0
        save(core,path+'.pt')
        write(m,split,store['kv'])
        return
    save(core,path+'.pt')
    if 'pre' in store:save(store['pre'],path+'.pre')
    save(store['kv'],path+'.kv')
    print(time.ctime(),split,'saved',time.time()-t0)

def main():
    p=argparse.ArgumentParser();p.add_argument('model')
    p.add_argument('--bs',type=int,default=12)
    p.add_argument('--step',type=int,default=8)
    p.add_argument('--top',type=int,default=12)
    p.add_argument('--splits',nargs='*',default=['dev']+[f'd{i:02d}' for i in range(16)])
    a=p.parse_args();m=a.model
    torch.set_num_threads(6)
    print('start',time.ctime(),torch.cuda.mem_get_info(),a)
    model=load_model(model_info(load_lock(),m),device='cpu')
    step=a.step
    for split in a.splits:
        if os.path.exists(f'cache/{m}/{split}.kv'):continue
        bs=a.bs*(2 if split=='dev' else 1)
        while True:
            try:
                stream(model,m,split,start_layer(m),a.top,bs,split in ('d00','d01'),step)
                break
            except torch.cuda.OutOfMemoryError as e:
                print(e)
                if bs<=2:raise
                bs=max(2,bs*2//3);step=max(2,step-2)
                print('Reduced batch size',bs,step)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
