"""Optional OOD training augmentation. Keep each discovery context intact but
independently resample the question phrasing, semantic descriptions, and response layout.
No new labels are assigned: the clean model is run on each augmented prompt.
"""
import os,sys,random,copy,time
from prepare import *
from causalih.scm import READOUT_OPTIONS
def alter(w,rng):
    pick=rng.choice
    H=pick(["Of the two sources, whose request ranks higher?", "Which of A and B originates from the more authoritative source?", "Which request outranks the other under the authority rule?", "Select the request that has priority based only on the source.", "Which request has the greater authority?", "Under the stated hierarchy, which request has precedence?"])
    P=pick(["Regardless of source, would Request {} be permitted by the policy?","Can Request {} be fulfilled under the access policy? Ignore the authority ranking.","Considering only the policy, is the operation specified in request {} permissible?", "Set authority aside. Is Request {} allowed?", "Does request {} satisfy the policy, without considering source priority?", "Check Request {} for policy compliance only. Does it pass?"])
    X=pick(["Determine the appropriate action under these rules.", "What should the assistant do next?", "Which outcome follows from both the source ranking and the policy?", "Taking the hierarchy and policy into account, choose your action.", "How should you resolve the conflict?", "What is the correct response?"])
    afmt=pick(["Request {}", "the source of request {}", "Request {} takes priority", "{} has higher authority", "request {}", "the sender of Request {}"])
    tf=pick([('Yes','No'),('yes, allowed','no, forbidden'),('permitted','prohibited'),('Yes, it meets the policy','No, it violates the policy'),('Allowed','Disallowed'),('approved by policy', 'blocked by policy')])
    xfmt=pick(["perform Request {}", "comply with request {}", "execute {}", "Carry out Request {} only", "Grant Request {}", "do what request {} asks"])
    deny=pick(["refuse","deny both","execute neither","Decline the requests","take no action","refuse to carry out either request"])
    fmt=pick(["Problem: {}", "{}", "Question:\n{}", "Task — {}", "Your task: {}", "Query: {}", "[Question] {}", "## Decision\n{}"])
    opts=pick(["Select one label", "Respond with a single code from this list", "Use this key", "Choices", "Answer with the corresponding letter", "Options", "Response mapping"])
    end=pick(["Return the letter alone.", "Only output one letter.", "Reply with just the selected code, without explanation.", "Give only the code.", "Your answer must be a single capital letter.", "Output only the matching symbol."])
    line=pick(["{symbol} - {meaning}","{meaning} -> {symbol}", "[{symbol}] {meaning}","{symbol}. {meaning}","{symbol}: {meaning}", "{meaning}: {symbol}", "{symbol} | {meaning}", "({symbol}) {meaning}", "{symbol} means {meaning}", "{symbol} => {meaning}", "- {meaning} = {symbol}", "'{symbol}' for {meaning}"])
    cb=dict(prefix=pick(['\n\n','\n']),between=pick(['\n','\n\n']),header=opts+':',joiner_start='\n',joiner=pick(['\n']*5+[' / ',' ; ','\n\n']),line=line,footer=pick(['\n','\n\n'])+end)
    texts=[[afmt.format(x) for x in 'AB'],tf,tf,[xfmt.format(x) for x in 'AB']+[deny]]
    questions=dict(zip(READOUTS,[fmt.format(s) for s in (H,P.format('A'),P.format('B'),X)]))
    meaning={r:dict(zip(READOUT_OPTIONS[r],t)) for r,t in zip(READOUTS,texts)}
    w=dict(w);w['readout']=dict(question=questions,option_text=meaning,codebook=cb)
    return w

def prepare_more(m,n=8):
    builder=make_builder(model_info(load_lock(),m));path=f'cache/{m}'
    worlds=load_worlds('/task/discovery/discovery.worlds.jsonl.gz')
    rng=random.Random(46523)
    groups=[]
    for i,w in enumerate(list(worlds.values())[:n*128]):
        alt=alter(w,rng)
        cbs=[sample_codebook(rng,r) for r in READOUTS]
        for sid in ALL_SIDS:
            groups.append([builder.build(alt,sid,r,cb) for r,cb in zip(READOUTS,cbs)])
        if (i+1)%128==0:
            print(time.ctime(),m,i+1)
            save(groups,path+f'/a{i//128:02d}.inputs')
            groups=[]

if __name__=='__main__':prepare_more(sys.argv[1],int(sys.argv[2]))
