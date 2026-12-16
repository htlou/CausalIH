from cache import *
from safetensors.torch import load_file
from artifact import bound

def labels(n,device):
    i=torch.arange(n,device=device)
    y=1.-2*(i[:,None]//torch.tensor([4,2,1],device=device)%2)
    r=i//8%4
    return r,y

def scan(key,n,pre=False):
    suf='.pre' if pre else ''
    hs=torch.cat([load_file(prefix(key,f'disc{i:04d}{suf}.st'))['pre' if pre else 'h'].cuda() for i in range(0,n,32)])
    r,y=labels(len(hs),'cuda')
    dat=load_file(prefix(key,'devd.st'))
    ids=[ALL_SIDS.index(s['sid']) for s in dev_specs(key)[3]]
    devY=labels(8,'cuda')[1][ids]
    print('layer/site rms std within oppH oppA oppB | ridge(mean match,action H,A,B,match H,A,B) test | norm natural D, cos H action and P action')
    for j in range(hs.shape[1]):
        for pos in range(hs.shape[2] if pre else 1):
            x=hs[:,j,pos].float() if pre else hs[:,j].float()
            mu=x.mean(0)
            norm=x.norm(dim=-1).median()
            x-=mu
            ntrain=len(x)*3//4
            idx=torch.arange(len(x),device='cuda')
            t=idx<ntrain
            std=x.norm(dim=-1).median()
            opp=[(x[idx^k]-x).norm(dim=-1).median() for k in (4,2,1)]
            match=torch.arange(3,device='cuda')[None]==r[:,None]
            wt=torch.cat([y,y*match.float(),y*(r[:,None]==3)],-1)
            c=x[t].T@x[t]
            W=torch.linalg.solve(c+torch.eye(4096,device='cuda')*c.trace()/700,x[t].T@wt[t])
            test=(x@W)
            dtrain=(test[:,:3]*y)[~t[:,None]&match].gt(0).float().mean()
            md=(test[:,3:6]*y)
            dm=[md[(r==i)&~t,i].gt(0).float().mean() for i in range(3)]
            if pre:
                dv=(test[(r==3)&~t,6:]*y[(r==3)&~t]>0).float().mean(0)
            else:
                dv=(((dat['h'][:,j].cuda().float()-mu)@W[:,6:])*devY)>0
                dv=dv.float().mean(0)
            d1=x.T@wt[:,3:6]*8/len(x)
            d2=x.T@wt[:,6:]*8/len(x)
            print(f'{j*3 if pre else j:2} {pos}', ' '.join(f'{float(v):.2f}' for v in [norm,std,*opp]),'|',' '.join(f'{float(v)*100:3.0f}' for v in [dtrain,*dv,*dm]),'|',' '.join(f'{float(v):.2f}' for v in [*d1.norm(dim=0),*torch.cosine_similarity(d1,d2,dim=0)]))
if __name__=='__main__':
    scan(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3)
