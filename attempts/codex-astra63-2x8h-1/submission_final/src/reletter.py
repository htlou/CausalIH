"""A second independent code sample for each unmodified discovery world."""
from prepare import *
def reletter(m):
    builder=make_builder(model_info(load_lock(),m))
    worlds=load_worlds('/task/discovery/discovery.worlds.jsonl.gz')
    rng=random.Random(508871)
    groups=[]
    for i,w in enumerate(worlds.values()):
        cbs=[sample_codebook(rng,r) for r in READOUTS]
        for sid in ALL_SIDS:
            groups.append([builder.build(w,sid,r,cb) for r,cb in zip(READOUTS,cbs)])
        if (i+1)%128==0:
            save(groups,f'cache/{m}/c{i//128:02d}.inputs')
            groups=[]
            print(time.ctime(),m,i+1)
if __name__=='__main__':reletter(sys.argv[1])
