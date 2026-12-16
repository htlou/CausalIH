"""Can clean decision states support reliable cross-world reading of each donor bit?"""
from probe import *
import torch.nn.functional as F
from torch import nn

def performance(y,s):
    det=(y*s)>0
    auth=y[:,0]>0
    vals=[*det.float().mean(0)]
    for i in (1,2):
        active=auth if i==1 else ~auth
        vals.extend([det[active,i].float().mean(),det[~active,i].float().mean()])
    return [round(v.item(),4) for v in vals]
def mlp(x,y,xt):
    clf=nn.Sequential(nn.Linear(x.shape[1],160),nn.SiLU(),nn.Linear(160,3)).cuda()
    opt=torch.optim.AdamW(clf.parameters(),lr=.003,weight_decay=.04,fused=True)
    losses=[]
    for j in range(720):
        if j==520:opt.param_groups[0]['lr']=.00075
        sel=torch.randint(0,len(x),(448,),device='cuda')
        opt.zero_grad(set_to_none=True)
        logits=clf(F.dropout(x[sel],.15))
        loss=F.softplus(-y[sel]*logits).mean()
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    return [clf(t).detach() for t in xt]

def study(key):
    torch.set_num_threads(4)
    torch.manual_seed(7835)
    layers=list(range(18,29,2))+[21,23,31,35] if key=='0' else list(range(11,21))+[24,31]
    layers=sorted(layers)
    tags=['disc','aug1']
    print(timestr(),'loading donor states')
    def inputs(tag):
        h=load_file(prefix(key,tag+'.st'))['h']
        return h.reshape(-1,4,8,h.size(1),4096)[:,3,:,layers].reshape(-1,len(layers),4096)
    x=torch.cat([inputs(f'{t}{i:04d}') for i in range(0,2048,32) for t in tags])
    xt=[load_file(prefix(key,t+'d.st'))['h'][:,layers] for t in ['dev','shift']]
    ids=[ALL_SIDS.index(s['sid']) for s in dev_specs(key)[3]]
    devY=labels(8,'cuda')[1][ids]
    y=labels(len(x),'cuda')[1]
    out={}
    for j,l in enumerate(layers):
        h=x[:,j].float().cuda()
        mu=h.mean(0)
        h-=mu
        d=[t[:,j].cuda().float()-mu for t in xt]
        c=h.T@h
        W=torch.linalg.solve(c+torch.eye(4096,device='cuda')*c.trace()/15000,h.T@y)
        rep=dict(ridge=[performance(devY,t@W) for t in d])
        eig,U=torch.linalg.eigh(c)
        e=eig[-1024:].clamp_min(0)/len(h)
        P=U[:,-1024:]*(e+e.mean()*.05).pow(-.43)
        P=P/(h[:4096]@P).square().mean().sqrt()
        scores=mlp(h@P,y,[t@P for t in d])
        rep.update(mlp=[performance(devY,s) for s in scores])
        print(timestr(),l,rep)
        out[l]=rep
    json.dump(out,open('runs/donor_probe_'+key+'.json','w'),indent=2)
if __name__=='__main__':study(sys.argv[1])
