"""Score the cached outputs using the same subset as local_eval --max-worlds."""
import sys,numpy as np
from prepare import cases
from causalih.evaluate import score_artifact
from design import short
def score(m,path,n):
    cs=cases(m)
    keep=set(sorted(set(c['recipient']['world_id'] for c in cs))[:n])
    rows=[i for i,c in enumerate(cs) if c['recipient']['world_id'] in keep]
    return score_artifact([cs[i] for i in rows],np.load(path)[rows])
if __name__=='__main__':print(short(score(sys.argv[1],sys.argv[2],int(sys.argv[3]))))
