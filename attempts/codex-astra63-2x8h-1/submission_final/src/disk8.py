"""Append-only shared FP8 cache for training. The quantization matches packed.py.
Cache order follows complete passes over discovery. Only dev/v data uses full BF16
projections. --prune removes the BF16 training KV after writing and verification.
"""
from packed import Packed,PackedView
import argparse,torch,time,json,os,numpy as np

def info(m):
    root=f'cache/{m}/packed'
    if os.path.exists(root+'.json'):
        return json.load(open(root+'.json')),root
    return {'chunks':[]},root

def names(n):
    return ['dabc'[i//16]+'%02d'%(i%16) for i in range(n)]

def view(m,split_list):
    meta,root=info(m)
    n=len(split_list)
    if meta['chunks'][:n]!=split_list:return None
    shapes=meta['shape']
    sz=int(np.prod([n]+shapes))
    z=torch.from_file(root+'.z',size=sz,dtype=torch.uint8).view(n*shapes[0],*shapes[1:])
    s=torch.from_file(root+'.s',size=sz//shapes[-1],dtype=torch.bfloat16).view(*z.shape[:-1],1)
    return PackedView(z,s)

def write(m,name,kv):
    root=f'cache/{m}/packed'
    meta,_=info(m)
    n=len(meta['chunks'])
    assert name==names(n+1)[-1]
    print(time.ctime(),m,'compress',name,kv.shape)
    if n==0:meta['shape']=list(kv.shape)
    assert list(kv.shape)==meta['shape']
    pack=Packed([kv],0,True)
    for suf,data in [('.z',pack.z),('.s',pack.s)]:
        path=root+suf
        data=data.view(torch.uint8).numpy()
        if not n:open(path,'wb').close()
        offset=int(n*data.size)
        with open(path,'r+b') as f:
            assert os.stat(path).st_size>=offset
            f.truncate(offset)
            f.seek(offset);data.tofile(f)
        raw=np.memmap(path,dtype=np.uint8,offset=offset,mode='r',shape=data.shape)
        for i in range(0,len(raw),128):
            assert np.array_equal(raw[i:i+128],data[i:i+128])
        del raw
    meta['chunks'].append(name)
    json.dump(meta,open(root+'.json.tmp','w'))
    os.replace(root+'.json.tmp',root+'.json')
    print(time.ctime(),m,'saved',name)

def convert(m,n,prune=False):
    from tail import read
    for name in names(n):
        path=f'cache/{m}/{name}.kv'
        if name not in info(m)[0]['chunks']:
            write(m,name,read(m,name,'kv'))
        if prune and os.path.exists(path):
            os.remove(path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('n',type=int)
    p.add_argument('--prune',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(4)
    convert(a.model,a.n,a.prune)
