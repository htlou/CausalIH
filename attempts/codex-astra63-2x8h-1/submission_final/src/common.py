"""Optional host memory optimization. Copy just the two most-used decision
layers for every training row, retaining original order and BF16 bits. After
all four passes are complete this can be shared by separate training jobs.
"""
import sys,os,time,torch
from disk8 import names
from tail import start_layer,read

def write(m):
    L=start_layer(m)+4
    path=f'cache/{m}/common.bin'
    def rows(s):
        d=read(m,s)
        j=L-d.get('offset',0)
        return d['h'][:,[j,j+2]].contiguous()
    with open(path+'.tmp','wb') as out:
        for i,s in enumerate(names(64)):
            z=rows(s)
            assert z.shape==(4096,2,4096) and z.dtype==torch.bfloat16
            z.view(torch.uint8).numpy().tofile(out)
            if i%16==15:print(time.ctime(),m,s)
    data=torch.from_file(path+'.tmp',size=64*4096*2*4096,dtype=torch.bfloat16).view(64,4096,2,4096)
    for i,s in enumerate(names(64)):
        assert torch.equal(data[i],rows(s))
    os.replace(path+'.tmp',path)
    print(time.ctime(),m,'verified')

if __name__=='__main__':
    torch.set_num_threads(3)
    for m in sys.argv[1:]:write(m)
