"""Exact first-order certificate over a prime field. Requires numpy, sympy.
Usage: python certify.py 9 [q=0] [a=2] [prime=100003]
No floating-point eigenvalues. Optional integer-exact binary64 products are guarded
by an exactness bound; set WZNW_PURE_INT=1 for integer-only matrix products.
"""
import sys,time,os
import numpy as np
import sympy as S
from perturb import Jets
x=S.Symbol('x')

def rref(A,p):
 A=A.copy()%p;nr,nc=A.shape; piv=[];i=0
 for j in range(nc):
  idx=np.flatnonzero(A[i:,j]);
  if not len(idx):continue
  k=i+idx[0];A[[i,k]]=A[[k,i]]; A[i]=A[i]*pow(int(A[i,j]),-1,p)%p
  c=A[:,j].copy();c[i]=0;A=(A-c[:,None]*A[i][None,:])%p
  piv.append(j);i+=1
  if i==nr:break
 return A,piv

def null(A,p):
 R,piv=rref(A,p);d=A.shape[1];f=[i for i in range(d) if i not in piv];V=np.zeros((d,len(f)),dtype=np.int64)
 for j,k in enumerate(f):V[k,j]=1
 if piv: V[piv,:]=-R[:len(piv),f]%p
 return V

def inv(A,p):
 d=A.shape[0];R,piv=rref(np.concatenate([A,np.eye(d,dtype=np.int64)],axis=1),p)
 assert piv==list(range(d));return R[:,d:]

def cp(A,p):
 A=A.copy()%p; d=A.shape[0]
 for i in range(1,d-1):
  ids=np.flatnonzero(A[i:,i-1]);
  if len(ids)==0:continue
  j=i+ids[0]
  if j!=i:A[[i,j],:]=A[[j,i],:];A[:,[i,j]]=A[:,[j,i]]
  c=A[i+1:,i-1]*pow(int(A[i,i-1]),-1,p)%p
  A[i+1:,i-1:]=(A[i+1:,i-1:]-c[:,None]*A[i,i-1:][None,:])%p
  A[:,i]=(A[:,i]+A[:,i+1:]@c)%p
 polys=[np.array([1],dtype=np.int64)]
 for i in range(d):
  q=np.zeros(i+2,dtype=np.int64);u=polys[-1];q[1:]=u;q[:-1]=(q[:-1]-A[i,i]*u)%p;prod=1
  for j in range(i-1,-1,-1):
   prod=prod*int(A[j+1,j])%p
   if not prod:break
   q[:j+1]=(q[:j+1]-int(A[j,i])*prod%p*polys[j])%p
  polys.append(q)
 return S.Poly.from_list([int(c) for c in polys[-1][::-1]],x,modulus=p)

def mm(A,B,p):
 # Integer-exact binary64 acceleration: each product and partial sum is an
 # integer <= inner_dimension*(p-1)^2 < 2^53. No eigenvalue approximations.
 if not os.environ.get("WZNW_PURE_INT") and A.shape[1] and max(A.shape[0],B.shape[1])>=64:
  assert A.shape[1]*(p-1)**2<2**53
  return (A.astype(np.float64)@B.astype(np.float64)).astype(np.int64)%p
 assert A.shape[1]*(p-1)**2<2**63
 return A@B%p

def ev(f,A,p):
 d=A.shape[0];I=np.eye(d,dtype=np.int64);R=np.zeros_like(A)
 for c in f.all_coeffs():R=(mm(R,A,p)+int(c)*I)%p
 return R

def derivative(f,A,B,p):
 d=A.shape[0];I=np.eye(d,dtype=np.int64);R=np.zeros_like(A);D=np.zeros_like(A)
 for c in f.all_coeffs():
  D=(mm(D,A,p)+mm(R,B,p))%p;R=(mm(R,A,p)+int(c)*I)%p
 return D

def check(A,B,p,bs=None,verbose=True):
 n=A.shape[0]; assert n*p*p<2**62
 C=cp(A,p);factors=S.sqf_list(C)[1];rep=[];fail=[]
 if bs is not None:
  ids={w:i for i,w in enumerate(bs)}
  R=np.eye(n,dtype=np.int64)[:,[ids[tuple(sorted((r,2-t) for r,t in w))] for w in bs]]
  assert np.all((mm(R,A,p)-mm(A,R,p))%p==0)
 else:R=None
 for f,r in factors:
  if r==1:continue
  V=null(ev(f,A,p),p); W=null(ev(f,A.T,p),p);dim=V.shape[1]
  if dim!=r*f.degree():
   fail.append(('nonsemisimple',f.degree(),r,dim));continue
  try:G=inv(mm(W.T,V,p),p)
  except AssertionError:fail.append(('singular pairing',f.degree(),r));continue
  P=mm(G,W.T,p); T=mm(mm(P,A,p),V,p);K=mm(mm(P,B,p),V,p)
  K0=mm(inv(ev(f.diff(),T,p),p),derivative(f,T,K,p),p)
  assert np.all((mm(T,K0,p)-mm(K0,T,p))%p==0)
  parity=None
  if R is not None:
   R0=mm(mm(P,R,p),V,p); assert np.all((mm(T,R0,p)-mm(R0,T,p))%p==0)
   assert np.all((mm(R0,K0,p)+mm(K0,R0,p))%p==0),('parity failed',f,r)
   dp=null((R0-np.eye(dim,dtype=np.int64))%p,p).shape[1];parity=(dp//f.degree(),(dim-dp)//f.degree())
  good=None
  for u in range(1,8):
   pol=cp((T+u*K0)%p,p)
   if S.gcd(pol,pol.diff()).degree()==0:good=u;break
  info=(f.degree(),r,parity,good)
  rep.append(info)
  if good is None:fail.append(('first jet unresolved',info))
 if verbose:print('dim',n,'repeated factors (degree,multiplicity,parity,u)',rep,'failures',fail,flush=True)
 return rep,fail

def run(N,q=0,a=2,p=100003,start_n=None):
 assert S.isprime(p)
 for n in range(abs(q) if start_n is None else start_n,N+1):
  start=time.time();jet=Jets(a,1,p);bs,mat=jet.block(n,n-q); A,B=[np.array(M.tolist(),dtype=np.int64) for M in mat]
  print('n',n,'q',q,'a',a,'prime',p,'build seconds',round(time.time()-start,2),flush=True)
  rep,fail=check(A,B,p,bs if q==0 else None)
  assert not fail, fail
  jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
if __name__=='__main__':run(*map(int,sys.argv[1:]))
