"""Exact characteristic-zero, symbolic-a parity divisibility checks."""
import sympy as S
from sympy.polys.matrices import DomainMatrix
from perturb import Jets
import sys,time
x,a=S.symbols('x a')

def parity(bs,A):
 idx={w:i for i,w in enumerate(bs)};plus=[];minus=[]
 for i,w in enumerate(bs):
  j=idx[tuple(sorted((r,2-t) for r,t in w))]
  if j<i:continue
  v=S.zeros(len(bs),1);v[i]=1
  if i==j:plus.append((i,v))
  else:
   v[j]=1;plus.append((i,v.copy()));v[j]=-1;minus.append((i,v))
 out=[]
 for vectors in (plus,minus):
  ids=[i for i,v in vectors]; V=S.Matrix.hstack(*(v for i,v in vectors)) if vectors else S.zeros(len(bs),0);M=(A*V).extract(ids,range(len(vectors)));assert (A*V-V*M).applyfunc(S.expand)==S.zeros(len(bs),len(vectors));out.append(M)
 return out

def run(N):
 for n in range(3,N+1):
  t=time.time();jet=Jets(a,0);bs,(A,)=jet.block(n,n);Ap,Am=parity(bs,A)
  K=S.QQ.poly_ring(a)
  pp=[]
  for M in [Ap,Am]:
   D=DomainMatrix.from_Matrix(M.applyfunc(S.expand)).convert_to(K)
   C=D.charpoly();pp.append(S.Poly.from_list([K.to_sympy(c) for c in C],x,domain=K))
  assert pp[0].rem(pp[1]).is_zero
  print('n',n,'dim plus/minus',Ap.rows,Am.rows,'divisibility true','seconds',round(time.time()-t,2),flush=True)
  jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
if __name__=='__main__':run(int(sys.argv[1]))
