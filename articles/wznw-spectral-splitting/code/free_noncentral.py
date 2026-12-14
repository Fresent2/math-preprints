"""Check q>0 free contraction blocks; oscillator reflection covers q<0."""
import sys,time,json
import numpy as np
import sympy as S
from perturb import Jets
from certify import cp,check

def run(n,p=100003,a=2):
 jet=Jets(a,0,p);result=[]
 for q in range(1,n+1):
  start=time.time();bs,(M,)=jet.block(n,n-q);A=np.array(M.tolist(),dtype=np.int64);C=cp(A,p);g=S.gcd(C,C.diff()).degree()
  print('n',n,'q',q,'dim',len(bs),'gcd_degree',g,'seconds',round(time.time()-start,2),flush=True)
  result.append((q,len(bs),g))
 return result
if __name__=='__main__':run(*map(int,sys.argv[1:]))
