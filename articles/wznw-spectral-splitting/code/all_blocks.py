"""Check every relative-weight block by the first jet, not just q=0.
The optional q-reflection theorem could halve checks; here we compute both signs.
"""
import sys,time,json
from pathlib import Path
import numpy as np
import sympy as S
from perturb import Jets
from certify import check,cp

def main(lo,hi):
 p=100003;a=2;data=[]
 for n in range(lo,hi+1):
  t=time.time();jet=Jets(a,1,p); fail=[];blocks=[]
  for q in range(-n,n+1):
   bs,mat=jet.block(n,n-q);A,B=[np.array(M.tolist(),dtype=np.int64) for M in mat]
   C=cp(A,p)
   if S.gcd(C,C.diff()).degree():
    rep,bad=check(A,B,p,bs if q==0 else None,False)
   else:rep,bad=[],[]
   blocks.append({'q':q,'dim':len(bs),'repeated_factors':rep,'failures':bad})
   if bad:fail.append(q)
   if rep or bad:print('n,q',n,q,'dim',len(bs),'rep',rep,'bad',bad,flush=True)
  print('GRADE',n,'blocks',len(blocks),'dim total',sum(b['dim'] for b in blocks),'failed q',fail,'seconds',round(time.time()-t,2),flush=True)
  data.append({'n':n,'blocks':blocks});Path(f'all_blocks_{lo}_{hi}.json').write_text(json.dumps(data,indent=2))
  jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
if __name__=='__main__':main(*map(int,sys.argv[1:]))
