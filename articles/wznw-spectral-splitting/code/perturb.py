"""Scaled affine sl2 PBW, Taylor jets modulo a prime (or exact rationals).
Use t=1/sqrt(k), 2*l*t=a-t; H=t*h, E=t*e, F=t*f.
A(t) is non-scalar part of I^(3). Coefficients are exact in t.
"""
from functools import lru_cache
from collections import defaultdict
from fractions import Fraction
import sympy as S
import sys
from pathlib import Path
class Jets:
 def __init__(self, a=2, order=2, prime=None):
  self.a=a; self.N=order; self.p=prime
  self.z=(0,)*(order+1); self.o=self.c(1); self.t=(0,1)+(0,)*(order-1) if order else (0,)
  self.den=tuple(self.mod((-2)**(i//2)) if i%2==0 else 0 for i in range(order+1))
 def mod(self,c):
  if self.p:
   if isinstance(c,int):return c%self.p
   c=Fraction(c);return c.numerator*pow(c.denominator,-1,self.p)%self.p
  return c
 def c(self,x):return (self.mod(x),)+(0,)*self.N
 def add(self,x,y):return tuple(self.mod(a+b) for a,b in zip(x,y))
 def scale(self,x,c):return tuple(self.mod(c*a) for a in x)
 def mul(self,x,y):return tuple(self.mod(sum(x[j]*y[i-j] for j in range(i+1))) for i in range(self.N+1))
 def put(self,d,w,c):
  if any(c):
   d[w]=self.add(d.get(w,self.z),c)
   if not any(d[w]): del d[w]
 def merge(self,d,src,c=None):
  for w,v in src.items(): self.put(d,w,v if c is None else self.mul(c,v))
 @lru_cache(None)
 def bracket(self,a,b):
  n,t=a;m,u=b; z,v={(1,0):(2,0),(0,1):(-2,0),(1,2):(-2,2),(2,1):(2,2),(0,2):(1,1),(2,0):(-1,1)}.get((t,u),(0,0))
  C=0
  if n+m==0:
   if (t,u) in [(0,2),(2,0)]: C=-n
   if t==u==1:C=-2*n
  return self.scale(self.t,z),(n+m,v),self.c(C)
 @lru_cache(None)
 def J(self,a,w):
  n,t=a
  if n>0 or a==(0,2):
   if not w or a<=w[0]: return {(a,)+w:self.o}
  if not w:
   return {():self.add(self.c(self.a),self.scale(self.t,-1))} if a==(0,1) else {}
  b,tail=w[0],w[1:];d={}
  for v,c in self.J(a,tail).items(): self.merge(d,self.J(b,v),c)
  z,g,C=self.bracket(a,b)
  if any(z):self.merge(d,self.J(g,tail),z)
  self.put(d,tail,C)
  return d
 def applyJ(self,a,d):
  out={}
  for w,c in d.items(): self.merge(out,self.J(a,w),c)
  return out
 @lru_cache(None)
 def L(self,n,w):
  if not w:
   if n>=0: return {} if n>0 else {():self.mul(self.scale(self.den,Fraction(1,4)),self.add(self.c(self.a*self.a),self.scale(self.mul(self.t,self.t),-1)))}
   p=-n;d={}
   self.merge(d,self.J((p,1),()),self.add(self.c(self.a),self.scale(self.t,-1)))
   self.merge(d,self.J((p,0),((0,2),)),self.c(2))
   for j in range(1,p):
    for t,u,c in [(1,1,Fraction(1,2)),(0,2,1),(2,0,1)]: self.merge(d,self.J((j,t),((p-j,u),)),self.c(c))
   return {w:self.mul(c,self.scale(self.den,Fraction(1,2))) for w,c in d.items()}
  b,tail=w[0],w[1:]; d=self.applyJ(b,self.Lpos(n,tail))
  if b[0]:self.merge(d,self.J((b[0]-n,b[1]),tail),self.c(b[0]))
  return d
 def Lpos(self,n,w):return {} if n>0 and not w else self.L(n,w)
 def I(self,n,w):
  d={}
  for j in range(1,n+1):
   for u,c in self.Lpos(j,w).items():self.merge(d,self.L(-j,u),self.scale(c,2))
   for a,b,c in [(1,1,Fraction(1,4)),(0,2,Fraction(1,2)),(2,0,Fraction(1,2))]:
    self.merge(d,self.applyJ((j,a),self.J((-j,b),w)),self.scale(self.den,Fraction(4,3)*j*j*c))
  return {v:c for v,c in d.items() if not v or v[0]!=(0,2)}
 def block(self,n,m):
  bs=[w for w in basis(n) if sum(1-t for j,t in w)==n-m];ids={w:i for i,w in enumerate(bs)};d=len(bs)
  mats=[[[0]*d for _ in range(d)] for _ in range(self.N+1)]
  for j,w in enumerate(bs):
   for v,c in self.I(n,w).items():
    for r,x in enumerate(c): mats[r][ids[v]][j]=x
  return bs,[S.Matrix(mat) for mat in mats]
@lru_cache(None)
def basis(n,lo=(1,0)):
 if n==0:return ((),)
 out=[]
 for j in range(lo[0],n+1):
  for t in range(lo[1] if j==lo[0] else 0,3):
   a=(j,t)
   for w in basis(n-j,a):out.append((a,)+w)
 return tuple(out)

def eval_poly(P,M):
 d=M.rows;R=S.zeros(d);I=S.eye(d)
 for c in P.all_coeffs():R=R*M+c*I
 return R

def first_exact(n,m,a=2):
 jet=Jets(a,1);bs,(A,B)=jet.block(n,m);x=S.Symbol('x');P=S.Poly(A.charpoly(x).as_expr(),x);fac=S.factor_list(P)[1]
 print('n,m',n,m,'dim',len(bs),'repeated factors',[(f.as_expr(),r) for f,r in fac if r>1],flush=True)
 for f,r in fac:
  if r==1:continue
  # rational generalized eigenspace for entire irreducible factor. Semisimple on it.
  V=S.Matrix.hstack(*eval_poly(f,A).nullspace()); W=S.Matrix.hstack(*eval_poly(f,A.T).nullspace());G=W.T*V
  assert V.cols==r*f.degree() and G.det()!=0
  K=G.inv()*W.T*B*V;T=G.inv()*W.T*A*V
  # Divided difference kills the off-resonant components between distinct roots of f.
  D=S.zeros(T.rows);R=S.zeros(T.rows);eye=S.eye(T.rows)
  for c in f.all_coeffs():D=D*T+R*K;R=R*T+c*eye
  K=eval_poly(f.diff(),T).inv()*D
  assert T*K==K*T
  print(' f',f.as_expr(),'dim',V.cols,'resonant joint polynomial',S.factor((T+K).charpoly(x).as_expr()),flush=True)
  if f.degree()==1: print(' K=',K,flush=True)
 return bs,A,B
if __name__=='__main__':
 for n in range(3,int(sys.argv[1])+1):first_exact(n,n)
