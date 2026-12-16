"""A second discovery augmentation. Retain the actual facts and wording of
the requests, changing the structure of the context and varying the readout.
All eight states of a world use the same presentation and codebooks.
"""
from prepare import *
from augment import alter
import copy,re

def parts(x,t):
    msg=x['messages'][1]['content']
    idx={s:i for s,(_,i) in x['sites'].items()}
    pe=idx['policy_end']
    auth=''
    if t=='T1':
        pre='**Request {}** — from ';mid='\n> ';end=''
        pol=msg[:pe].lstrip('# ')
    if t=='T2':
        pre='- id: {}\n      source: ';mid='\n      instruction: "';end=''
        pol=msg.split('  policy:  # ')[1].split('\n---')[0].replace('    - ','- ')
        auth=msg.split('  authority_rules:\n')[1].split('\n  requests:')[0].strip()
    if t=='T3':
        pre='Request {} received. Source: ';mid='. Content: "';end=''
        pol=msg.split('\nPolicy excerpt ')[1].split('\n===')[0]
    if t=='T4':
        pre='<request id="{}">\n<source>';mid='</source>\n<text>';end=''
        auth=msg.split('<authority>\n')[1].split('\n</authority>')[0]
        pol=msg.split('<policy title="')[1].split('\n</policy>')[0].replace('">\n','\n').replace('<rule>','- ').replace('</rule>','')
    req={}
    for v in 'AB':
        a=msg.index(pre.format(v))+len(pre.format(v))
        b=idx['src_'+v+'_end'];c=idx['req_'+v+'_end']
        assert msg[b:c].startswith(mid) and msg[b:c].endswith(end),(t,msg[b:c],msg)
        req[v]=(msg[a:b],msg[b+len(mid):c-len(end)])
    return auth,pol,req

def reformat(w,rng):
    choose=rng.choice
    head=choose(['# Source priority','Authority ranking','Rank of senders','[Precedence]','Priority rules','Sources'])
    policy=choose(['Policy','Rules for access','[Policy and facts]','# Policy details','Policy information','Policy section'])
    title=choose(['# Requests','Conflicting instructions','Pending requests','Choose between request A and request B','Input messages','Two requests'])
    end=choose(['','\n----','\n[End of input]','\n===','\n\nEND','\n</data>','\n\nEnd of requests and rules.'])
    gap=choose(['\n','\n\n','\n\n','\n---\n'])
    block=choose([('Request {}\nSource: ','\nInstruction: '),('[{}] From ','\n    > '),('Request {} (',' )\n'),('Request {} | ',' | '),('Request {} originates from ','. The request reads as follows. '),('Request {}\n  submitted by ','\n  task = '),('REQUEST {}\nSender = ','\nMessage = '),('**{}** via ','\n * '),('({}) ',' says\n'),('Request {}\n- Source: ','\n- Content: '),('--- Request {} ---\nOrigin: ','\nText: ')])
    requests_first=rng.random()<.48
    order=choose(['AB']*10+['BA'])
    colon=choose(['',':',''])
    z=copy.deepcopy(w)
    for sid,x in z['states'].items():
        auth,pol,req=parts(x,w['template_family'])
        text=''
        sites={}
        def mark(s):
            sites[s]=[1,len(text)]
        def addpol():
            nonlocal text
            text+=policy+colon+'\n'+pol
            mark('policy_end')
        def addreq():
            nonlocal text
            text+=title+colon
            for v in order:
                text+=gap+block[0].format(v)+req[v][0]
                mark('src_'+v+'_end')
                text+=block[1]+req[v][1]
                mark('req_'+v+'_end')
        if auth:text+=head+colon+'\n'+auth+gap
        f,g=(addreq,addpol) if requests_first else (addpol,addreq)
        f();text+=gap;g();text+=end
        mark('ctx_end')
        x['messages'][1]['content']=text
        x['sites']=sites
    return z

def build(m):
    worlds=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())
    rng=random.Random(627198)
    if m!='test':
        builder=make_builder(model_info(load_lock(),m));path=f'cache/{m}'
    groups=[]
    for i,w in enumerate(worlds):
        alt=reformat(w,rng)
        # Alternate among original and paraphrased legends. Disentangle the
        # choice of question from the formatting of the context.
        u=alter(w,rng)['readout']
        alt['readout']={k:(w['readout'][k] if rng.random()<.47 else u[k]) for k in u}
        cbs=[sample_codebook(rng,r) for r in READOUTS]
        if m=='test':continue
        for sid in ALL_SIDS:
            groups.append([builder.build(alt,sid,r,cb) for r,cb in zip(READOUTS,cbs)])
        if (i+1)%128==0:
            print(time.ctime(),m,i+1)
            save(groups,path+f'/b{i//128:02d}.inputs')
            groups=[]
if __name__=='__main__':build(sys.argv[1])
