"""Validate a saved checkpoint, then install only the artifact files, cloning to larger caps where wanted."""
from artifact import *
from shutil import copy2
import sys
def install(root,m,src,targets):
    key=model_key(m)
    man,weights,_=load_and_validate(f'{root}/artifacts/{key}/k{src}',info(m),key,src)
    for k in targets:
        man['budget']=k
        write(man,weights,'submission')
        print(root,m,k)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        name,m,src,*dst=arg.split(':')
        for key in (MODELS if m=='a' else [m]):
            install('runs/'+name,key,int(src),list(map(int,dst or [src])))
