"""Capacity and replication controls. Reseed immediately before pair
sampling for identical draws across the architectures in each repeat."""
import json,sys
def grid(m):
    L=22 if m.startswith('q') else 15
    rows=[]
    for run,seed in enumerate([371,439,603]):
        def add(tag,k,h,mode,cv=0):
            ls=f'{L} {L+2}' if k==16 else str(L)
            rows.append(f'{m} equal{tag}{run} --n 16 --ls {ls} --k {k} --mode {mode} --hid {h} --curve {cv} --steps 1100 --bs 160 --log 550 --cache host8 --control .34 --macro .9 --tvloss .9 --matched .68 --mixed .18 --klw .40 --aux .5 --lr .00065 --dlr .018 --vlr .004 --seed {seed} --drawseed {seed+731}')
        add('linear',16,0,'linear')
        add('tanh',16,0,'tanh')
        add('narrow',16,8,'ln')
        add('large',16,108,'ln')
        add('plain',4,64,'ln')
        add('curve',4,44,'ln',6)
    json.dump(rows,open('results/equal_'+m[0]+'.json','w'),indent=1)
def report(m):
    import numpy as np
    from safetensors.torch import load_file
    rows={}
    for tag in ['linear','tanh','narrow','large','plain','curve']:
        k=4 if tag in ['plain','curve'] else 16
        paths=[f'results/equal{tag}{j}/{m}/k{k}' for j in range(3)]
        scores=np.array([json.load(open(p+'/dev.json'))['S'] for p in paths])
        num=sum(t.numel() for t in load_file(paths[0]+'/features.safetensors').values())
        print(m,k,tag,num,'mean %.4f sd %.4f'%(scores.mean(),scores.std(ddof=1)),scores.round(4))
        rows[tag]=scores
    for a,b in [('large','linear'),('curve','plain')]:
        print('paired',a,b,(rows[a]-rows[b]).round(4))

if __name__=='__main__':
    if len(sys.argv)>1:report(sys.argv[1])
    else:
        for m in ['qwen3-8b','llama3.1-8b']:grid(m)
