"""Asynchronous sparse KV streaming for larger training sets."""
import torch
from concurrent.futures import ThreadPoolExecutor
class KVStream:
    def __init__(self,cache,schedule,offset,slots=4):
        self.cpu=cache[:,offset:]
        self.order=schedule[:,:,0].contiguous().cpu()
        self.size=(schedule.shape[1],*self.cpu.shape[1:])
        self.inputs=[torch.empty(self.size,dtype=cache.dtype,pin_memory=True) for _ in range(slots)]
        self.bufs=[torch.empty(self.size,dtype=cache.dtype,device='cuda') for _ in range(slots)]
        self.output=torch.empty_like(self.bufs[0])
        self.staged=[torch.cuda.Event() for _ in self.inputs]
        self.read=[torch.cuda.Event() for _ in self.inputs]
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.queue=ThreadPoolExecutor(1)
        self.slots=slots
        self.tasks=[self.queue.submit(self.fetch,j) for j in range(slots)]
    def fetch(self,i):
        if i>=len(self.order):return
        j=i%self.slots
        if i>=self.slots:self.staged[j].synchronize()
        with torch.cuda.stream(self.stream):
            torch.index_select(self.cpu,0,self.order[i],out=self.inputs[j])
            if i>=self.slots:self.read[j].wait()
            self.bufs[j].copy_(self.inputs[j],non_blocking=True)
            self.staged[j].record()
    def advance(self,i):
        j=i%self.slots
        self.tasks[j].result()
        self.staged[j].wait()
        self.output.copy_(self.bufs[j])
        self.read[j].record()
        self.tasks[j]=self.queue.submit(self.fetch,i+self.slots)
    def finish(self):
        self.queue.shutdown()
        torch.cuda.current_stream().synchronize()
