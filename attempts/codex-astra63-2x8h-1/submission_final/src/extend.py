"""Extract the additional discovery views directly into the shared FP8 cache.
Run prepare.py, extract.py, augment.py and reformat.py for the inputs first.
The length argument counts all chunks, including those already in the cache.
"""
import argparse,torch,time,gc
from disk8 import names,info
from extract import extract,start_layer
from causalih.models import load_lock,model_info,load_model

def extend(m,n,bs=18,force_staged=False):
    torch.set_num_threads(5)
    while torch.cuda.mem_get_info()[0] < 8*10**9:
        print('waiting for prefill memory',time.ctime(),torch.cuda.mem_get_info())
        time.sleep(30)
    staged=force_staged or torch.cuda.mem_get_info()[0]<21*10**9
    if staged:
        from stream import stream
        bs=min(bs,14)
    model=load_model(model_info(load_lock(),m),device='cpu' if staged else 'cuda')
    for split in names(n):
        if split in info(m)[0]['chunks']:continue
        print('extending',m,split,time.ctime(),torch.cuda.mem_get_info())
        while True:
            try:
                if staged:stream(model,m,split,start_layer(m),12,bs,False,8,disk8=True)
                else:extract(model,m,split,start_layer(m),12,bs,False,disk8=True)
                break
            except torch.cuda.OutOfMemoryError:
                if bs<=3:raise
                bs=max(3,bs//2)
                print('retry with smaller batches',bs)
            gc.collect()
            torch.cuda.empty_cache()
        print('finished',time.ctime(),m,split)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('n',type=int)
    parser.add_argument('--staged',action='store_true',help='Stage eight layers and use batches of at most 14 contexts')
    args=parser.parse_args()
    extend(args.model,args.n,force_staged=args.staged)
