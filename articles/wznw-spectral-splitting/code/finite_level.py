"""Direct finite-level certificates, independent of the contraction argument.
Uses the previous unscaled PBW implementation and exact modular Hessenberg CP.
Run python finite_level.py 0 12. All parameters reduced in F_100003.
"""
import sys,time,json
from pathlib import Path
import numpy as np
import sympy as S
from certify import cp,mm
sys.path.insert(0,str(Path(__file__).parent/'previous_reference'))
import wznw_simple_spectrum as aff

p=100003;aff.P=p;aff.k=47;aff.l=10

def kunscaled(n,w):
 d={}
 for r in range(1,n+1):
  for a,b,c,s in [(2,0,1,1),(0,2,1,-1),(0,1,2,1),(1,0,2,-1),(1,2,0,1),(2,1,0,-1)]:
   v=aff.applyJ((r,a),aff.applyJ((-r,b),aff.J((0,c),w)))
   aff.add(d,v,s*aff.inv(4*r))
 return {v:c for v,c in d.items() if not v or v[0]!=(0,2)}

def run(lo,hi,check_kondo_until=8):
 assert S.isprime(p) and aff.k!=-2%p
 report=[]
 for n in range(lo,hi+1):
  t=time.time(); blocks={}
  for w in aff.basis(n):blocks.setdefault(sum(1-u for r,u in w),[]).append(w)
  records=[]
  for q,bs in sorted(blocks.items()):
   d=len(bs);ids={w:i for i,w in enumerate(bs)};A=np.zeros((d,d),dtype=np.int64);K=A.copy()
   for j,w in enumerate(bs):
    for v,c in aff.I(n,w).items():A[ids[v],j]=c
    if n<=check_kondo_until:
     for v,c in kunscaled(n,w).items():K[ids[v],j]=c
   if n<=check_kondo_until:assert not ((mm(A,K,p)-mm(K,A,p))%p).any(),(n,q)
   C=cp(A,p);g=S.gcd(C,C.diff()).degree()
   records.append({'q':q,'dim':d,'gcd_degree':g})
  aff.J.cache_clear();aff.L.cache_clear()
  print('n',n,'blocks',len(records),'dim',sum(r['dim'] for r in records),'maxdim',max(r['dim'] for r in records),'failed',[r['q'] for r in records if r['gcd_degree']],'Kondo checked',n<=check_kondo_until,'s',round(time.time()-t,2),flush=True)
  report.append({'n':n,'blocks':records,'kondo_checked':n<=check_kondo_until})
  Path(f'finite_level_{lo}_{hi}.json').write_text(json.dumps({'p':p,'k':aff.k,'ell':aff.l,'grades':report},indent=2))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
