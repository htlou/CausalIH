"""Train on matched donor interventions for all four corners of a pair
of variables. Run reggrid.py first, then pass these lists to sweep.py.
"""
import os,json,torch
from causalih.data import load_worlds

def replace(indices,p,batch):
    assert batch%8==0
    # The first half of each batch is exactly as usual. The remainder has
    # batch/8 sets of four rows in the order 00,10,01,11 relative to the
    # recipient bits. Both groups are swapped in all four rows.
    rr,dd,mask,tt=indices
    n=len(p)
    r=torch.arange(n).repeat_interleave(3)
    pairs=torch.tensor([[4,2],[4,1],[2,1]]).repeat(n,1)
    a,b=pairs.T
    y=p[torch.stack([r,r^(a*4),r^(b*4),r^((a+b)*4)],1)]
    valid=y[:,:,3].max(1).values<=.5
    interior=(y[:,0]-y[:,1]-y[:,2]+y[:,3]).abs().sum(-1)*.5>=.25
    big=interior&valid
    prob=valid.float()/valid.sum()+big.float()/big.sum()
    pick=torch.multinomial(prob,len(rr)//8,True)
    r=r[pick];a,b=pairs[pick].T
    w=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())
    names=sorted({x['domain'] for x in w})
    dom=torch.tensor([names.index(x['domain']) for x in w]).repeat(1+n//65536)[:n//32]
    d=torch.empty_like(r)
    for j in range(len(names)):
        pool=torch.where(dom!=j)[0]
        sel=dom[r//32]==j
        d[sel]=pool[torch.randint(len(pool),(int(sel.sum()),))]
    group=a+b
    state=(torch.randint(8,r.size())&~group)|((r//4)&group)
    d=d*32+state*4+3
    change=torch.stack([0*a,a,b,group],1)*4
    selected=((group[:,None]&torch.tensor([4,2,1]))!=0).float()
    for x,v in zip(indices,(r[:,None].expand_as(change),d[:,None]^change,
                            selected[:,None,:].expand(-1,4,-1),r[:,None]^change)):
        x.view(-1,batch,*x.shape[1:])[:,batch//2:]=v.reshape(-1,batch//2,*x.shape[1:])
    return indices

def penalty(p,t):
    z=(p-t)[len(p)//2:].view(-1,4,4)
    diff=z[:,0]-z[:,1]-z[:,2]+z[:,3]
    return .5*diff.square().sum(1).mean()

def configs():
    for c in 'ql':
        entries=json.load(open(f'results/reg_{c}.json'))
        orig=next(row for row in entries if row.split()[1]=='reglarge')
        runs=[orig.replace(' reglarge ',' quartet'+name+' ')+f' --corners {weight}'
              for name,weight in [('all',0.),('fit',.5),('high',2.)]]
        json.dump(runs,open(f'results/quartet_{c}.json','w'),indent=1)

if __name__=='__main__':configs()
