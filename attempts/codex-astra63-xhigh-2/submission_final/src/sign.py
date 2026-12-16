"""Authority classification controls on the early probe split."""
from authority import *
from torch import nn
import torch.nn.functional as F

def experiment(key,device='cpu'):
    torch.manual_seed(2274)
    torch.set_num_threads(6)
    ls=hlayers(key)
    out={}
    for l in ([17,18] if key=='0' else [10,11,12]):
        x=torch.stack([load_file(prefix(key,tag+'_probe.st'))['x'][:,ls.index(l)].float() for tag in ['disc','aug2']]).to(device)
        labels=(1.-2.*(torch.arange(x.size(1),device=device)%2))
        ix=torch.arange(len(labels),device=device)
        held=(ix>=512)&(ix<1024)
        h=x[:,~held].flatten(0,1)
        y=labels[~held].repeat(2)
        mu=h.mean(0)
        h=h-mu
        val=x[:,held]-mu
        def accuracy(p):
            return [float(u) for u in ((p*labels[held])>0).float().mean(1)]
        c=h.T@h/len(h)
        if device=='cpu':eig,U=map(torch.from_numpy,np.linalg.eigh(c.numpy()))
        else:eig,U=torch.linalg.eigh(c)
        eig=eig.clamp_min(0.)
        scores={}
        for reg in (500,5000,20000,100000,500000,2000000):
            w=U@((U.T@(h.T@y))/(len(h)*(eig+eig.sum()/reg)))
            scores[f'ridge{reg}']=accuracy(val@w)
        for r,penalty in [(1024,.08),(4096,.12)]:
            e=eig[-r:]
            P=U[:,-r:]*(e+e.mean()*penalty).pow(-.5)
            d,v=h@P,val@P
            for width in [0,8,96]:
                clf=nn.Linear(r,1) if not width else nn.Sequential(nn.Linear(r,width),nn.SiLU(),nn.Linear(width,1))
                clf=clf.to(device)
                opt=torch.optim.AdamW(clf.parameters(),lr=.005,weight_decay=.15)
                for j in range(480):
                    ids=torch.randint(0,len(d),(384,),device=device)
                    u=F.dropout(d[ids],.25)
                    opt.zero_grad(set_to_none=True)
                    pred=clf(u).flatten()
                    loss=F.softplus(-pred*y[ids]).mean()
                    loss.backward()
                    if j==360:opt.param_groups[0]['lr']=.0008
                    opt.step()
                scores[f'n{r}_{width}']=accuracy(clf(v).squeeze(-1).detach())
        out[l]=scores
        print(timestr(),l,scores)
    json.dump(out,open(f'runs/sign{key}.json','w'),indent=2)
if __name__=='__main__':experiment(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'cpu')
