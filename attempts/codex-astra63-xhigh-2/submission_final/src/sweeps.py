"""Matching and exploratory experiments on discovery.

Write JSON lists used by fit.py --sweep. The selected runs and their complete
settings are recorded in recipes.json and can be run directly via reproduce.py.
"""
import json
from pathlib import Path

def setup(g):
    a,b=(23,24) if g==0 else (16,17)
    alt=22 if g==0 else 15
    base=dict(layers=str(a),rank=512,keep=.18 if g==0 else .14,same=.16 if g==0 else .11,dlr=.019,lr=.0025,drop=.08,kl=.68,lastkl=.045,steps=780,bs=352,arch='mlp',width=144,k=16,penalty=.005)
    return a,b,alt,base
def stage(g):
    a,b,alt,base=setup(g)
    tests=[('alt',dict(layers=str(alt))),('sbase',{}),('dbl',dict(layers=f'{a},{b}',width=100)),('dbl2',dict(layers=f'{alt},{b+1}',width=100)),
          ('dbl3',dict(layers=f'{alt},{a}',width=100)),('tri',dict(layers=f'{alt},{a},{b+1}',width=74)),
          ('quad',dict(layers=f'{alt-1},{alt},{a},{b+2}',width=56)),('lin4',dict(arch='linear',k=4)),('nn4',dict(width=64,k=4)),('blk4',dict(block=9,width=42,k=4)),
          ('lin16',dict(arch='linear')),('lin64',dict(arch='linear',k=64)),('mlp64',dict(k=64,width=256)),('dbl64',dict(layers=f'{alt},{b}',k=64,width=256))]
    return [base|dict(name='s2'+name)|args for name,args in tests]

def third(g):
    a,b,alt,base=setup(g)
    base.update(layers=f'{alt},{a}',keep=.19 if g==0 else .14,same=.185 if g==0 else .12,down=.5 if g==1 else 0.,balance=.86,width=112,pres=True,rank=640,bs=384,steps=1100)
    pairs=[
    ('v1',{}),
    ('v2',dict(layers=f'{a},{b}')),
    ('v3',dict(aux=.35,align=.15)),
    ('v4',dict(rank=192,drop=.05)),
    ('v5',dict(rank=1280,reg=.2,power=.27)),
    ('v6',dict(keep=.23,same=.25,kl=.46,lastkl=.01)),
    ('v7',dict(balance=.99,floor=.02,down=.0,kl=.42,lastkl=.015)),
    ('v8',dict(noise=.4,rank=896,drop=0.,aux=.45)),
    ('v9',dict(align=.45)),
    ('v10',dict(width=112,arch='tanh',aux=.4,regz=.03)),
    ('v11',dict(layers=f'{alt},{a},{b}',width=240,k=64,aux=.3)),
    ('v12',dict(layers=f'{alt},{a},{b},{b+3}',width=208,k=64)),
    ('v13',dict(layers=f'{alt},{b},{b+2}',width=320,k=64,aux=.2)),
    ('v14',dict(layers=f'{a},{b+1}',k=64,width=416,rank=1024,aux=.25)),
    ('v15',dict(layers=f'{alt},{a},{b}',width=512,k=256)),
    ('v16',dict(layers=f'{a},{b},{b+2},{b+4}',width=480,k=256,rank=1024,aux=.5)),
    ('v17',dict(layers=f'{alt}',width=45,k=4,block=8,aux=.5)),
    ('v18',dict(layers=f'{alt}',width=56,k=4,block=5,rank=896)),
    ('v19',dict(layers=f'{alt}',width=56,k=4,block=5,aux=.5,regz=.015)),
    ('v20',dict(layers=f'{alt}',width=64,k=4,arch='linear')),
    ('v21',dict(layers=f'{alt}',width=67,k=4,arch='mlp',aux=.3,rank=256)),
    ('d1',dict(layers=f'{alt}',arch='das',k=16,lr=.0012)),
    ('d2',dict(layers=f'{alt}',arch='das',k=64,lr=.0012)),
    ('d3',dict(arch='linear',k=16)),
    ('d4',dict(arch='linear',k=64)),
    ('d5',dict(arch='das',k=64,lr=.0012)),
    ]
    return [base|dict(name='s3'+name)|args for name,args in pairs]

def mixed(g):
    a,b,l,base=setup(g)
    pair=f'{l},{a}'
    tri=f'{l},{a},{b}'
    early=f'{l-1},{l},{b}'
    quad=f'{l-1},{l},{a},{b+1}'
    base.update(layers=pair,k=16,width=112,rank=896,steps=1450,bs=448,keep=.175 if g==0 else .125,
                same=.19 if g==0 else .125,drop=.04,noise=.28,aux=.35,down=.5 if g==1 else 0,
                kl=.6,lastkl=.03,lr=.002,pres=True,balance=.88,warm=48,ema=.032)
    tests=[
    ('a',{}),
    ('b',dict(norm=True)),('c',dict(align=.12)),('d',dict(hard=.45,same=.21,regz=.008)),
    ('e',dict(rank=320,noise=.2,norm=True)),('f',dict(rank=192,aux=.1,noise=.14)),
    ('g',dict(rank=1024,reg=.16,power=.3)),('h',dict(rank=448,basis='diff',norm=True)),
    ('i',dict(rank=384,basis='blend',norm=True)),('j',dict(rank=256,basis='fisher',align=.06)),
    ('k',dict(matchtag=True,origin=.64,align=.07)),
    ('l',dict(layers=tri,width=76,norm=True)),('m',dict(layers=early,width=76)),
    ('n',dict(layers=quad,width=56,norm=True,rank=512)),
    ('o',dict(arch='linear',drop=0.,noise=.08,aux=0.,rank=1024,power=.3,reg=.1)),
    ]
    results=[base|dict(name='mix'+name)|cfg for name,cfg in tests]
    tiny=base|dict(k=4,block=8,layers=str(l),width=44,noise=.18)
    configs=[
    dict(),dict(norm=True),dict(rank=384,basis='blend',norm=True),dict(rank=512,basis='diff',norm=True),
    dict(layers=str(a),norm=True,width=47),dict(layers=str(l-1),norm=True,width=47),dict(block=0,arch='linear',noise=.06,aux=0.),
    dict(block=0,width=64,norm=True),dict(block=0,width=64),dict(norm=True,rank=320,regz=.025,hard=.3)]
    results+=[tiny|dict(name=f'small{i}')|cfg for i,cfg in enumerate(configs)]
    vq=tiny|dict(arch='vq',block=0,prototypes=8,width=36,aux=.25,dlr=.035,temperature=.5,anneal=.57,drop=.04)
    vqs=[dict(),dict(norm=True),dict(norm=True,layers=str(a)),dict(norm=True,layers=str(l-1)),dict(norm=True,basis='blend',rank=448),dict(latent=3,width=40,prototypes=9,norm=True),dict(temperature=.38,prototypes=6,width=46,rank=512),dict(prototypes=10,width=26,rank=512)]
    results+=[vq|dict(name=f'code{i}')|cfg for i,cfg in enumerate(vqs)]
    wide=base|dict(k=64,width=240,layers=tri,steps=1600,noise=.34)
    wideconfigs=[dict(),dict(norm=True),dict(norm=True,rank=448),dict(layers=early,norm=True,align=.10),dict(layers=early,rank=768),
        dict(layers=quad,width=208,rank=768),dict(layers=quad,rank=1024,width=212,align=.12,norm=True),
        dict(layers=pair,width=352,rank=1024,align=.09,hard=.3),dict(layers=pair,width=328,norm=True),
        dict(rank=384,basis='blend',norm=True),dict(layers=pair,width=320,arch='linear',aux=0.,noise=.10,power=.34)]
    results+=[wide|dict(name=f'wide{i}')|cfg for i,cfg in enumerate(wideconfigs)]
    big=wide|dict(k=256,width=512)
    results+=[big|dict(name=f'big{i}')|cfg for i,cfg in enumerate([dict(),dict(norm=True),dict(layers=quad,rank=1024,align=.08,norm=True),dict(layers=early,hard=.3)])]
    return results

def deep(g):
    a,b,l,base=setup(g)
    std=mixed(g)[6].copy()
    std.update(steps=1250,bs=400)
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    enc=dict(expand=256,norm=True)
    res=dict(expand=224,norm=True,before=True,res=True,width=108)
    spline=dict(spline=3.,dlr=.034)
    shared=dict(shared=20,block=48,width=44)
    blend=dict(basis='blend',rank=448,power=.43,reg=.03)
    results=tag('expand',std,[dict(),enc,res,res|dict(gate=True,width=96),enc|dict(gate=True,width=96),enc|dict(post=True,before=True),
        enc|blend,enc|dict(layers=f'{l-1},{l},{a}',width=68,post=True)])
    small=mixed(g)[17].copy()
    small.update(steps=1250,bs=400)
    tiny=dict(expand=144,norm=True)
    results+=tag('knot',small,[dict(),tiny,tiny|dict(before=True,post=True),
        tiny|dict(gate=True,width=43),tiny|dict(res=True,before=True,width=43),
        spline,spline|shared,shared,spline|shared|tiny,
        spline|dict(block=10,width=41),spline|dict(block=12,width=34,basis='pca',rank=1024,power=.3,reg=.16),
        spline|shared|dict(layout='0012',layers=str(a)),dict(layers=f'{l},{a}',layout='12,00',block=6,width=26),
        dict(layers=f'{l},{a}',layout='012,0',block=6,width=22)])
    vq=mixed(g)[26].copy()
    vq.update(steps=1250,bs=400)
    results+=tag('cate',vq,[dict(),blend,dict(layers=str(a))|blend,
        dict(expand=80,width=35),dict(expand=144,before=True,res=True,width=34),
        dict(prototypes=12,width=27,latent=3),dict(width=38,prototypes=8,temperature=.3,anneal=.85)])
    return results

def hybrid(g,ctx):
    a,b,l,base=setup(g)
    pair=f'{l},{a}'
    tri=f'{l},{a},{b}'
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    pre='ctx' if ctx else 'mono'
    std=mixed(g)[6].copy()
    std.update(steps=1250,bs=400,width=100)
    blend=dict(basis='blend',norm=True,rank=384,power=.43,reg=.03)
    results=tag(pre+'m',std,[dict(),blend,
        dict(layout=('1122,11222' if ctx else '11112222,1111222')),
        dict(layout='012,011222' if ctx else '00111222,0111222',hard=.22,keep=.18,same=.2),
        dict(block=9,width=88,norm=True),
        dict(expand=256,norm=True),
        dict(align=.18,matchtag=True),
        dict(layers=tri,width=72),
        dict(layers=pair,arch='linear',aux=0.,noise=.08,drop=.0)])
    if not ctx:
        small=mixed(g)[17].copy()
        small.update(steps=1250,bs=400)
        results+=tag('mono4v',small,[dict(),dict(layout='112'),dict(layout='122'),dict(spline=3.,dlr=.034),
            dict(shared=18,block=48,spline=3.,dlr=.034),
            dict(rank=1024,basis='pca',power=.30,reg=.16),
            dict(layers=str(a),spline=3.,dlr=.034)])
        vq=mixed(g)[26].copy()
        vq.update(steps=1250,bs=400,width=40)
        results+=tag('mono4q',vq,[dict(),blend,dict(layers=str(a))|blend,dict(layout='112',prototypes=9),dict(layout='122',prototypes=9)])
    larger=std|dict(k=64,width=240,layers=tri,noise=.3)
    results+=tag(pre+'l',larger,[dict(),blend,dict(layers=pair,width=352,expand=320,norm=True),dict(layers=pair,width=368,hard=.32),dict(expand=240,norm=True,align=.08)])
    return results

def paired(g,ctx=False):
    a,b,l,base=setup(g)
    pair=f'{l},{a}'
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    pre='paire' if not ctx else 'multiE'
    std=mixed(g)[6].copy()
    std.update(steps=1250,bs=400,width=102,keep=.185 if g==0 else .135,same=.19 if g==0 else .14)
    blend=dict(basis='blend',norm=True,rank=384,power=.43,reg=.03)
    results=tag(pre+'m',std,[dict(),blend,
        dict(layout=('11122,11222' if ctx else '1111222,1112222'),no_honly=True),
        dict(layout=('01122,01122' if ctx else '0111222,0111222'),keep=.2,same=.23),
        dict(block=9,width=87,norm=True),
        dict(expand=256,norm=True),
        dict(align=.12,matchtag=True),
        dict(layers=f'{l-1},{a}',hard=.3),
        dict(layers=pair,arch='linear',aux=0.,noise=.08,drop=.0)])
    if not ctx:
        vq=mixed(g)[26].copy()
        vq.update(steps=1250,bs=400,width=42,layout='12',no_honly=True,prototypes=10)
        results+=tag('paire4q',vq,[dict(),blend,dict(layers=str(a))|blend,dict(layers=str(a)),dict(prototypes=12,width=39)|blend,dict(prototypes=14,width=34)])
        small=mixed(g)[17].copy()
        small.update(steps=1250,bs=400,width=44,layout='12',no_honly=True,block=11)
        results+=tag('paire4v',small,[dict(),dict(spline=3.,dlr=.034),
            dict(shared=18,block=48,spline=3.,dlr=.034),
            dict(rank=1024,basis='pca',power=.30,reg=.16),
            dict(layers=str(a),spline=3.,dlr=.034)])
    larger=std|dict(k=64,width=368,layers=pair,noise=.3)
    results+=tag(pre+'l',larger,[dict(),blend,dict(expand=320,norm=True),dict(hard=.32),dict(layers=f'{l},{b}',norm=True,align=.08),dict(layout='1'*15+'2'*15+','+'1'*14+'2'*14,no_honly=True)])
    return results

def full(g):
    a,b,l,base=setup(g)
    pair=f'{l},{a}'
    tri=f'{l},{a},{b}'
    stem=mixed(g)[6]|dict(steps=1850,bs=448,warm=60,ema=.025)
    blend=dict(basis='blend',rank=448,reg=.03,power=.43,norm=True)
    std=stem|dict(origin=.46,matchtag=True,keep=.18 if g==0 else .135,same=.20 if g==0 else .14)
    wide=std|dict(k=64,layers=tri,width=256)
    large=std|dict(k=256,layers=tri,width=608)
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    # Controlled ablations with the same layer placement, sampling and latent budget.
    # In the matched reference runs randomization, coordinate noise and auxiliary
    # predictions are all disabled to facilitate the comparison.
    res=[]
    for k,layers,width in [(4,str(a if g==0 else l),64),(16,pair,112),(64,tri,256),(256,tri,480)]:
        opts=stem|dict(k=k,layers=layers,width=width,drop=0.,noise=0.,aux=0.,steps=1600)
        tests=[dict(arch='das',lr=.0012),dict(arch='linear'),dict(arch='mlp')]
        if k==4:
            tests+=[dict(arch='mlp',width=46,block=8),dict(arch='vq',width=36,prototypes=8,anneal=.57,temperature=.5,dlr=.035)]
        if k==16:
            tests+=[dict(arch='mlp',single=True),dict(arch='mlp',joint=True),dict(arch='linear',single=True)]
        res+=tag('ref%dv'%k,opts,tests)
    # Regularization, augmentation sampling and dimensionality
    res+=tag('rob',std,[dict(),blend,dict(origin=0,matchtag=False),dict(origin=.65),dict(power=.22,reg=.18,rank=1600),
        blend|dict(rank=640,norm=False),dict(swapaux=True),dict(align=.15,swapaux=True),dict(balance=1.,tvweight=.95,floor=.025),
        dict(balance=.8,tvweight=.15,hard=.3,keep=.22,same=.23),dict(layers=tri,width=79,swapaux=True),
        dict(expand=256,norm=True),dict(single=True),dict(single=True,aux=0.)])
    # Anchoring a leading coordinate of each group to the ground truth
    code0=dict(layout='012,0000011112222')
    code1=dict(layout='012,00112,00111222',layers=tri,width=76)
    anchored=std|dict(swapaux=True,anchor=.4)
    res+=tag('anc',anchored,[dict(),dict(anchorall=True),dict(arch='tanh',anchorall=True),
        code0|dict(arch='tanh'),code0|dict(anchor=.8),code1,code1|dict(arch='tanh',anchor=.8,partial=.35),
        dict(partial=.3),dict(partial=.6,anchor=.0),dict(partial=.2,anchor=.0),blend|dict(anchor=.2,anchorall=True)])
    res+=tag('full',wide,[dict(),blend,dict(swapaux=True),dict(swapaux=True,anchor=.3),dict(partial=.2,anchor=.2,swapaux=True),
        dict(origin=0,matchtag=False),dict(rank=640,basis='blend',reg=.03,power=.43,norm=True),dict(layers=f'{l-1},{l},{a},{b}',width=208)])
    res+=tag('cap',large,[dict(),blend,dict(rank=704,basis='blend',reg=.03,power=.43,norm=True),
        dict(anchor=.25,swapaux=True),dict(partial=.2,swapaux=True,anchor=.2,layers=f'{l-1},{l},{a},{b}',width=512)])
    return res

def four(g):
    a,b,l,base=setup(g)
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    std=mixed(g)[26]|dict(steps=2000,bs=448,warm=60,ema=.025,origin=.46,matchtag=True,layers=str(a if g==0 else l))
    blend=dict(basis='blend',rank=448)
    indirect=blend|dict(layers=str(l if g==0 else a))
    res=tag('fd',std,[dict(),blend,indirect,dict(layers=str(l if g==0 else a)),blend|dict(rank=672),
        dict(rank=1024,power=.3,reg=.16),dict(layers=str(a if g==1 else l),rank=1024,power=.3,reg=.16),
        blend|dict(anneal=.83,temperature=.43,lr=.0017),blend|dict(keep=.21,same=.22,hard=.15),
        blend|dict(prototypes=10,width=28),blend|dict(power=.29),blend|dict(partial=.18),
        blend|dict(origin=.60,matchtag=False),blend|dict(origin=0.,matchtag=False)])
    return res

def hybrid_full(g):
    a,b,l,base=setup(g)
    pair=f'{l},{a}'
    std=mixed(g)[6]|dict(steps=1950,bs=448,warm=64,ema=.024,origin=.44,matchtag=True,
             keep=.18 if g==0 else .14,same=.19 if g==0 else .14)
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    balance=dict(balance=1.,tvweight=.85,floor=.03)
    aug=dict(origin=0.,matchtag=False)
    blend=dict(basis='blend',rank=512,reg=.03,power=.43,norm=True)
    prefer=dict(layout='0112,0122')
    expand=dict(expand=240,width=99,norm=True)
    res=tag('bridge',std,[dict(),blend,aug,
        dict(swapaux=True),dict(swapaux=True,align=.1,origin=.60),expand,
        dict(width=92,expand=224,gate=True,norm=True),dict(arch='linear',aux=0.,noise=.06,drop=0.),
        prefer,prefer|balance|dict(swapaux=True),prefer|blend,prefer|expand,
        dict(layout='1122,1122',no_honly=True),dict(layout='012,01122'),
        dict(partial=.22,swapaux=True),dict(anchor=.24,swapaux=True,arch='tanh'),
        dict(single=True),dict(layers=f'{l},{b}')|prefer])
    tiny=std|dict(block=10,width=86,norm=True)
    res+=tag('bend',tiny,[dict(),dict(spline=3.,dlr=.03),blend,
       dict(shared=18,block=48,width=94,expand=152,spline=3.,dlr=.03),
       dict(expand=192,width=80,before=True),dict(rank=768,basis='blend',reg=.03,power=.43,layout='0112,0122')])
    vq=std|dict(arch='vq',layout='012,012',norm=True,width=77,prototypes=11,anneal=.6,temperature=.5,noise=.20,dlr=.033)
    res+=tag('bvq',vq,[dict(),blend,dict(layers=str(a if g==0 else l),width=96,prototypes=15,layout='001122')])
    wide=std|dict(k=64,width=376,noise=.31,swapaux=True)
    depth=dict(expand=352,norm=True)
    res+=tag('broad',wide,[dict(),dict(swapaux=False),aug,blend,
        dict(norm=True,rank=704,basis='blend',reg=.03,power=.43,swapaux=False),
        depth,dict(expand=256,width=312,norm=True,res=True,gate=True,before=True),
        dict(hard=.18,align=.12),dict(anchor=.25),dict(partial=.23),
        dict(layout='0'*4+'1'*12+'2'*12+','+'0'*4+'1'*12+'2'*12),
        dict(layers=f'{l},{b}'),dict(layers=f'{a},{b}'),balance|dict(rank=1280,power=.22),
        dict(single=True),dict(origin=.59,noise=.22,keep=.215,same=.215)])
    large=wide|dict(k=256,width=672)
    res+=tag('vault',large,[dict(),blend,aug,dict(swapaux=False,noise=.24),
        dict(norm=True,expand=448,before=True,res=True),dict(partial=.19,align=.06),
        dict(width=896,rank=1536,power=.25,anchor=.2),dict(width=1152,latent=112,norm=True)])
    # Ask the first coordinate at EACH layer to track its variable.
    for k,config in [(16,std),(64,wide),(256,large)]:
        res.append(config|dict(name=f'label{k}',anchor=.38,anchorall=True,partial=.17,swapaux=True))
    return res

def compact(g):
    a,b,l,base=setup(g)
    a0=paired(g,False)
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    common=dict(steps=2050,bs=448,warm=64,ema=.025,origin=.44,matchtag=True,keep=.18 if g==0 else .15,same=.195 if g==0 else .14)
    vq=next(c for c in a0 if c['name']=='paire4q1')|common
    nn=next(c for c in a0 if c['name']=='paire4v1')|common
    broaden=dict(origin=0.,matchtag=False)
    pca=dict(basis='pca',rank=1024,power=.3,reg=.16)
    res=tag('compact',nn,[dict(),pca,broaden,
        dict(layers=str(a)),pca|dict(layers=str(a)),dict(rank=704),dict(rank=704,power=.31),
        dict(spline=0.,dlr=.02),dict(spline=5),dict(expand=144),dict(expand=176,before=True,post=True,width=40),
        dict(expand=160,gate=True,width=40),dict(expand=160,res=True,before=True,width=40),
        dict(expand=144,block=48,shared=18),dict(block=48,shared=18),dict(block=48,shared=18)|pca,
        dict(swapaux=True),dict(partial=.24),dict(single_weight=1.6,balance=.95),dict(keep=.205,same=.23,hard=.14),
        dict(keep=.14,same=.12,kl=.4),dict(swapaux=True,anchor=.16),dict(layout='1,2',layers=f'{l},{a}',block=10,width=23)])
    res+=tag('index',vq,[dict(),pca,broaden,
        dict(layers=str(a)),dict(layers=str(a))|pca,
        dict(width=38,prototypes=12),dict(width=38,prototypes=12,layers=str(a)),dict(prototypes=8,width=49),
        dict(prototypes=14,width=32),dict(prototypes=14,width=32)|pca,
        dict(width=40,expand=104),dict(width=39,expand=128,before=True,res=True),
        dict(temperature=.33,anneal=.8),dict(temperature=.45,anneal=.7,rank=640),
        dict(swapaux=True),dict(partial=.24),dict(single_weight=1.6,balance=.95),dict(keep=.205,same=.23,hard=.14),
        dict(keep=.14,same=.12,kl=.4),dict(steps=2700,dlr=.026,lr=.0016,aux=.5),
        dict(rank=896,noise=.26,origin=.60)])
    return res

def matched_parameters(g):
    """Remove just the activation from our matched nonlinear reference models.
    Reuse the original fit for seed 1234, then repeat in pairs at the smaller budgets."""
    opts={r['k']:r for r in full(g) if r['name']==f"ref{r['k']}v2"}
    runs=[]
    for k in (4,16,64,256):
        for seed in ([1234,2413,4522] if k in (4,16) else [1234]):
            for arch in ['factor','mlp']:
                if arch=='mlp' and seed==1234:continue
                runs.append(opts[k]|dict(name=f'{arch}_{k}_{seed}',arch=arch,seed=seed))
    return runs

def four_sites(g):
    """Refinements motivated by H anchor results and full7/cap4 multi-site runs."""
    configs=full(g)
    get=lambda n: next(c for c in configs if c['name']==n)
    small=get('rob11')
    mid=get('full7')
    big=get('cap4')
    tag=lambda stem,from_,entries:[from_|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    common=dict(steps=2260,bs=448,seed=9964)
    anchored=dict(anchor=.28,swapaux=True)
    strong=anchored|dict(anchorall=True,anchor=.38)
    expand=dict(expand=224,width=194,norm=True)
    M=dict(expand=512,norm=True)
    dense=dict(latent=112,width=724,rank=1536)
    res=tag('fine',small|common,[anchored,strong,
        dict(width=74,layers=get('full0')['layers'],expand=176)|anchored,
        dict(width=97,layers=small['layers'],expand=240,anchor=.2,swapaux=True,partial=.2)])
    res+=tag('tower',mid|common,[anchored,strong,strong|dict(partial=.2),expand,expand|anchored,
                      expand|strong,dict(lr=.00165,dlr=.017,rank=1536,noise=.32,partial=.15,swapaux=True,anchor=.16)])
    res+=tag('dense',big|common,[
        dict(anchorall=True),dict(anchorall=True,partial=.0),dict(anchorall=True,partial=.08,norm=True,noise=.36),
        dict(partial=.0,noise=.31),dict(anchor=.0,partial=.0,swapaux=False),
        M,M|dict(anchorall=True,partial=.06,noise=.35),
        dense|dict(partial=.0,noise=.33),dense|dict(lr=.00145,dlr=.015,partial=.08,anchorall=True)])
    return res

def extended_hybrid(g):
    """Use the two communication stages together with strong residual encoders."""
    templates=hybrid_full(g)
    get=lambda name: next(a for a in templates if a['name']==name)
    tag=lambda stem,base,entries:[base|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    std=dict(bs=448,warm=72,ema=.021,seed=787,steps=2600,lr=.00172,dlr=.0175)
    shifted=dict(origin=.32,matchtag=False)
    high=dict(layout='012,01122')
    residual=dict(before=True,res=True,gate=True,width=95,expand=160,norm=True)
    leader=dict(anchor=.25,swapaux=True,anchorall=True,partial=.16)
    slim=get('bridge11')|std
    wide=get('broad6')|std
    large=get('vault4')|std
    opt=dict(width=704,gate=True,expand=640,noise=.37)
    reg=dict(keep=.21 if g==0 else .17,same=.22 if g==0 else .17,hard=.1)
    vq=get('bvq0')|dict(steps=2630,seed=787,anneal=.68,warm=72)
    res=tag('hyb',slim,[residual,high|residual,high|dict(swapaux=True),leader,
               dict(layers=slim['layers'],layout='01122,012',swapaux=True,origin=.35)])
    res+=tag('hyc',vq,[dict(),dict(temperature=.40,expand=104,res=True,before=True,width=67)])
    res+=tag('hyw',wide,[leader,reg,shifted,dict(width=340,expand=224,noise=.36,origin=.36,anchor=.15),dict(gate=False,anchor=.18,anchorall=True)])
    res+=tag('hyl',large,[opt,opt|reg,opt|leader,opt|shifted,leader,dict(anchor=.2,noise=.34,origin=.36,latent=124,rank=1536,width=928)])
    return res


def schedules(g):
    keep={'fine0','fine2','fine3','tower0','tower4','tower5','dense1','dense3','dense5','dense6','dense8'}
    return dict(
        s2=stage(g),s3=third(g),s4=mixed(g),deep=deep(g),
        mono=hybrid(g,False),ctx=hybrid(g,True),paire=paired(g,False),multie=paired(g,True),
        full=full(g),four=four(g),s6=full(g)+four(g),s7=hybrid_full(g),s8=compact(g),
        equal=matched_parameters(g)+[a for a in four_sites(g) if a['name'] in keep],
        finalh=extended_hybrid(g))

if __name__=='__main__':
    Path('tmp').mkdir(exist_ok=True)
    for g in range(2):
        for lab,exp in schedules(g).items():
            Path(f'tmp/{lab}{g}.json').write_text(json.dumps(exp,indent=2))

def two_signs(g):
    """Two saturated early sign coordinates leave a larger decision budget."""
    get=lambda name: next(a for a in extended_hybrid(g) if a['name']==name)
    seed=dict(steps=2200,seed=219,lr=.0019,dlr=.019)
    # Force 1 H coefficient in each layer for extra PA and PB capacity.
    pa=dict(layout='0111222,0111222')
    standard=dict(layout='')
    anchor=dict(anchor=.27,swapaux=True,anchorall=True,partial=.15)
    small=get('hyb0')|seed
    mid=get('hyw3')|seed
    big=get('hyl5')|seed|dict(latent=0,expand=0,before=False,res=False,width=896)
    shallow=get('hyb2')|seed|dict(width=112,expand=0,norm=False,swapaux=True,origin=.44)
    tag=lambda stem,base,entries:[base|dict(name=f'{stem}{i}')|cfg for i,cfg in enumerate(entries)]
    res=tag('two',small,[pa,standard,pa|anchor,standard|anchor])
    res+=tag('pairnet',shallow,[pa,pa|anchor,standard|anchor,standard|dict(norm=True,expand=256)])
    res+=tag('second',mid,[dict(),anchor,dict(anchor=.32,anchorall=True,partial=.08,noise=.28,origin=.48)])
    res+=tag('higher',big,[dict(),anchor,dict(width=656,rank=1024,expand=512,res=True,before=True,gate=True,anchorall=True,partial=.12)])
    return res
if __name__=='__main__':
    for g in range(2):
        Path(f'tmp/two{g}.json').write_text(json.dumps(two_signs(g),indent=2))
