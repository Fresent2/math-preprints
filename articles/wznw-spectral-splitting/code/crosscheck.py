"""Independent checks against Stage II exact affine and oscillator codes.
Also compares modular characteristic polynomials and exact integer products.
"""
import sys
from pathlib import Path
import sympy as S
import numpy as np
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import GF
from perturb import Jets
from certify import cp,mm
sys.path.insert(0,str(Path(__file__).resolve().parent/'previous_reference'))
import wznw_momentum_limit as free
import wznw_simple_spectrum as affine
p=100003

def check_free(N):
 free.P0=S.sqrt(2); checked=0
 for m in range(N+1):
  bs,M=free.matrix(m)
  for n in range(m,N+1):
   ix=[i for i,(shift,b) in enumerate(bs) if shift+n>=0]
   words=[tuple(sorted(((1,0),)*(n+bs[i][0])+bs[i][1])) for i in ix]
   A=M.subs(free.n,n).extract(ix,ix)+S.Rational(2*n,3)*S.eye(len(ix))
   h=[sum(t==1 for r,t in w) for w in words]
   A=S.Matrix(len(ix),len(ix),lambda i,j:S.simplify(A[i,j]*S.sqrt(2)**(h[j]-h[i])))
   jet=Jets(2,0);w0,(B,)=jet.block(n,m);ids=[words.index(w) for w in w0]
   assert A.extract(ids,ids)==B,(n,m)
   checked+=1;jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
 print('Free contraction compared to Stage II:',checked,'blocks',flush=True)

def check_affine(N):
 affine.P=p;affine.k=49;affine.l=10
 t=pow(7,-1,p);a=3;D=[1,0,4,0,4]
 dval=sum(c*pow(t,i,p) for i,c in enumerate(D))%p; checked=0
 for n in range(N+1):
  order=n+4;jet=Jets(a,order,p)
  for m in range(2*n+1):
   bs,Ms=jet.block(n,m);d=len(bs);idx={w:i for i,w in enumerate(bs)}
   result=np.zeros((d,d),dtype=np.int64)
   for i,c in enumerate(D):
    for j,M in enumerate(Ms[:order+1-i]):result=(result+c*pow(t,i+j,p)*np.array(M.tolist(),dtype=np.int64))%p
   result=result*pow(dval,-1,p)%p
   target=np.zeros_like(result)
   for j,w in enumerate(bs):
    for v,c in affine.I(n,w).items():
     i=idx[v];target[i,j]=c*pow(t,len(w)-len(v),p)%p
   assert np.array_equal(result,target),(n,m)
   checked+=1
  jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear();affine.J.cache_clear();affine.L.cache_clear()
 print('Full rational charge reconstructed and compared to independent affine PBW:',checked,'blocks',flush=True)

def check_linear_algebra():
 rng=np.random.default_rng(123)
 for n in (1,2,5,12,25,70):
  A=rng.integers(0,p,(n,n),dtype=np.int64)
  poly=S.Poly.from_list([int(c) for c in DomainMatrix.from_list(A.tolist(),GF(p)).charpoly()],S.Symbol('x'),modulus=p)
  assert poly==cp(A,p)
  B=rng.integers(0,p,(n,n),dtype=np.int64);assert np.array_equal(mm(A,B,p),A@B%p)
 print('Independent modular characteristic polynomial and integer multiplication: passed',flush=True)
if __name__=='__main__':check_linear_algebra();check_free(5);check_affine(4)
