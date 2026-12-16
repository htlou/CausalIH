"""Ridge diagnostics. Predict exogenous variables from action-query inputs;
predict internal preference and displacement axes from the shared readout pool.
Inputs are centered over training rows, with one scalar normalization per site.
"""
import sys,torch,time
from tail import read,bounds
from prepare import cases,dev_index
from causalih.scm import ALL_SIDS,READOUTS
from causalih.render import SITE_POSITIONS

def states():
    return torch.tensor([[1. if x==y else -1. for x,y in zip(s,'A11')] for s in ALL_SIDS])

def fit(x,y,z=.05):
    # dual/primal depending on dataset size
    avg=x.mean(0);x=x-avg;mu=y.mean(0); y=y-mu
    d=x.size(1)
    lam=x.square().sum()/d*z
    g=x.T@x;g.diagonal().add_(lam)
    u=torch.cholesky_solve(x.T@y,torch.linalg.cholesky(g))
    return u,mu-avg@u

def report(m,n,device='cpu',pre=False):
    dev=read(m,'dev')
    cs=cases(m);specs=dev_index(cs)[0]
    y=states()[[ALL_SIDS.index(s['sid']) for s in specs]]
    r=torch.tensor([READOUTS.index(s['readout']) for s in specs])
    x=[read(m,f'd{i:02d}') for i in range(n)]
    ytr=states().repeat(128*n,1).to(device);y=y.to(device);r=r.to(device)
    if pre:
        names=SITE_POSITIONS[:-1]
        pre=read(m,'d00','pre').view(-1,8,4,9,7,4096)
        yall=states().repeat(128,1).to(device)
        for j,L in enumerate((8,12,16,20,22,24,26,28,30)):
            for k,name in enumerate(names):
                h=pre[:,:,3,j,k].reshape(-1,4096).float().to(device);b=h.view(-1,8,4096)
                ofs=[]
                for v in (4,2,1):
                    diff=b-b[:,torch.arange(8)^v]
                    ofs.append(diff.norm(dim=2).median().item())
                W,a=fit(h[:768],yall[:768],.2)
                acc=((h[768:]@W+a).sign()==yall[768:]).float().mean(0).tolist()
                print('pre',L,name,'acc',*['%.2f'%t for t in acc],'norm',*['%.2f'%t for t in ofs])
    for L,B in enumerate(bounds(m)):
        if L<8 or (L<14 and L%2):continue
        xp=torch.cat([a['h'][:,L] for a in x]).float().to(device)
        xd=dev['h'][:,L].float().to(device)
        xact=xp[3::4]
        W,b=fit(xact,ytr,.3)
        z=xd@W+b
        acc=((z[r==3].sign()==y[r==3]).float().mean(0)).tolist()
        p=torch.cat([a['p'] for a in x]).to(device)
        t=ytr.repeat_interleave(4,0)
        # preference for options in a semantic code, referenced to middle value
        ap=torch.arange(len(xp),device=device)%4==3
        prefs=torch.stack([p[:,0]-p[:,1],(p[:,0]+p[:,1]-p[:,2])*ap],1)
        W,b=fit(xp,torch.cat([t,prefs],1),.3)
        zh=xd@W+b
        acc2=[((zh[r==j,j].sign()==y[r==j,j]).float().mean()).item() for j in range(3)]
        acc3=[((zh[r==j,3].sign()==(dev['p'].to(device)[r==j,0]-dev['p'].to(device)[r==j,1]).sign()).float().mean()).item() for j in range(4)]
        dh=xp.view(-1,8,4,4096)
        nat=[]
        for j,v in enumerate((4,2,1)):
            dif=(dh[:,:,j]-dh[:,torch.arange(8)^v,j])*ytr.view(-1,8,3)[:,:,[j]]
            nat.append(dif.mean((0,1)).norm().item()/B)
        def show(a):return ' '.join('%.3f'%i for i in a)
        print('L%02d'%L,'B %.2f'%B,'action',show(acc),'target',show(acc2),'pref',show(acc3),'paired/B',show(nat),'norm/B %.2f'%(xp.norm(dim=1).median()/B),'std/B %.2f'%(xp.std(dim=0).norm()/B))
if __name__=='__main__':
    torch.set_num_threads(12)
    report(sys.argv[1],int(sys.argv[2]),pre=len(sys.argv)>3)
