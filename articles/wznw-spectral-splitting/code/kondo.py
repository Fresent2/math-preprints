"""Exact scaled Kondo charge, K=t^3 sum_r (i eps^{abc} J_-r^b J_r^c)J_0^a/r.
No truncation of f0 until the full ordered product has acted.
"""
from fractions import Fraction
import sympy as S
from perturb import Jets,basis
from certify import cp,mm,ev
import numpy as np

def kondo(jet,n,w):
 d={}
 for r in range(1,n+1):
  for a,b,c,s in [(2,0,1,1),(0,2,1,-1),(0,1,2,1),(1,0,2,-1),(1,2,0,1),(2,1,0,-1)]:
   v=jet.applyJ((r,a),jet.applyJ((-r,b),jet.J((0,c),w)))
   jet.merge(d,v,jet.c(Fraction(s,4*r)))
 return {v:c for v,c in d.items() if not v or v[0]!=(0,2)}

def kblock(jet,n,m,bs=None):
 if bs is None: bs=[w for w in basis(n) if sum(1-t for j,t in w)==n-m]
 ids={w:i for i,w in enumerate(bs)};d=len(bs)
 mats=[[[0]*d for _ in range(d)] for _ in range(jet.N+1)]
 for j,w in enumerate(bs):
  for v,c in kondo(jet,n,w).items():
   for r,x in enumerate(c): mats[r][ids[v]][j]=x
 return [S.Matrix(mat) for mat in mats]

def check_jet(n,q,a,p,order=3):
 jet=Jets(a,order,p); bs,A=jet.block(n,n-q);K=kblock(jet,n,n-q,bs)
 A,K=([np.array(M.tolist(),dtype=np.int64) for M in L] for L in (A,K))
 for i in range(order+1):
  C=sum((mm(A[j],K[i-j],p)-mm(K[i-j],A[j],p)) for j in range(i+1))%p
  assert not C.any(), (n,q,i)
 assert np.array_equal(K[0],(np.eye(len(bs),dtype=np.int64)*jet.mod(Fraction(-a*q,4)))%p)
 jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
 return len(bs)

if __name__=='__main__':
 import sys,time
 N=int(sys.argv[1]) if len(sys.argv)>1 else 5
 for n in range(N+1):
  t=time.time();d=sum(check_jet(n,q,2,100003,2) for q in range(-n,n+1))
  print(n,d,'commutation through jet order 2',round(time.time()-t,2),flush=True)
