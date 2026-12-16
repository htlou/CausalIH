"""Optional reduced-memory training cache: per-vector powers of two and FP8 values.
For large runs store part in GPU memory and part on CPU. Dev always uses original BF16."""
import torch

class Packed:
    def __init__(self,kvs,offset,host=False):
        n=sum(x.size(0) for x in kvs)
        shape=(n,*kvs[0][:,offset:].shape[1:])
        device='cpu' if host else 'cuda'
        self.z=torch.empty(shape,dtype=torch.uint8,device=device)
        self.s=torch.empty((*shape[:-1],1),dtype=torch.bfloat16,device=device)
        start=0
        for chunk in kvs:
            for sl in chunk.split(128):
                x=sl[:,offset:].to('cuda')
                stop=start+len(sl)
                sc=(x.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-8)/416).log2().ceil().exp2()
                self.z[start:stop].copy_((x/sc).to(torch.float8_e4m3fn).view(torch.uint8))
                self.s[start:stop].copy_(sc)
                start=stop
    def sub(self,o):
        return PackedView(self.z[:,o:],self.s[:,o:])

class PackedView:
    def __init__(self,z,s):
        self.z=z;self.s=s;self.device=z.device
        self.buf=[None,None];self.events=None;self.cur=0
    def sub(self,o):
        return PackedView(self.z[:,o:],self.s[:,o:])
    def gather(self,rr):
        if self.device.type=='cuda':
            j=rr.cuda()
            z=self.z[j];s=self.s[j]
        else:
            i=self.cur
            if self.buf[i] is None or self.buf[i][0].size(0)!=len(rr):
                self.buf[i]=[torch.empty((len(rr),*v.shape[1:]),dtype=v.dtype,pin_memory=True) for v in [self.z,self.s]]
            if self.events is None:self.events=[torch.cuda.Event(),torch.cuda.Event()]
            self.events[i].synchronize()
            for src,dest in zip((self.z,self.s),self.buf[i]):
                torch.index_select(src,0,rr,out=dest)
            z,s=(x.cuda(non_blocking=True) for x in self.buf[i])
            self.events[i].record()
            self.cur=1-i
        return z.view(torch.float8_e4m3fn).bfloat16()*s
