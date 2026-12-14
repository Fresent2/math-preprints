"""Independent full Schur calculation from the original fixed-a jets.
Checks the sparse V-kernel formula in every nonempty charged block through grade 4.
"""
import sympy as S
from perturb import Jets,basis
from shifted_second_order import Laurent,neutral,moments,matrix,groups
from fractions import Fraction as F
from collections import defaultdict

def run(N=4,g=F(1,7)):
 a=S.Symbol('a');gamma=S.Rational(g.numerator,g.denominator);cnt=0;cols=0
 for n in range(N+1):
  jet=Jets(a,4)
  for q in range(-n,n+1):
   bs=[w for w in basis(n) if sum(1-t for r,t in w)==q];P=[i for i,w in enumerate(bs) if not neutral(w)];Q=[i for i,w in enumerate(bs) if neutral(w)]
   if not P:continue
   _,A=jet.block(n,n-q);d=len(bs)
   T=[S.zeros(d) for _ in range(5)]
   for b,M in enumerate(A):
    for i in range(5):
     h=b+2-i
     if h>=0:T[i]+=gamma**b*M.applyfunc(lambda v:S.expand(v).coeff(a,h))
   assert T[0]==S.diag(*(neutral(w) for w in bs))
   calc=Laurent(g);D=S.diag(*(calc.delta(bs[i]) for i in P))
   if Q:
    G=S.diag(*(S.Rational(1,neutral(bs[i])) for i in Q))
    QP=[m.extract(Q,P) for m in T];QQ=[m.extract(Q,Q) for m in T];PQ=[m.extract(P,Q) for m in T];PP=[m.extract(P,P) for m in T]
    X1=-G*QP[1];X2=-G*(QP[2]+QQ[1]*X1)
    E0=PP[2]+PQ[1]*X1;E1=PP[3]+PQ[2]*X1+PQ[1]*X2
    assert E0==D and E1==S.zeros(len(P))
    for key,ws in groups(n,q,g).items():
     sel=[P.index(bs.index(w)) for w in ws]; lam=S.Rational(2,3)*key
     X3=-G*(QP[3]+QQ[1]*X2+(QQ[2]-lam*S.eye(len(Q)))*X1)
     E2=PP[4]+PQ[3]*X1+PQ[2]*X2+PQ[1]*X3
     assert E2.extract(sel,sel)==matrix(calc,ws),(n,q,ws,E2.extract(sel,sel),matrix(calc,ws))
   else:
    assert T[2]==D and T[3]==S.zeros(d)
    for key,ws in groups(n,q,g).items():
     sel=[bs.index(w) for w in ws];assert T[4].extract(sel,sel)==matrix(calc,ws)
   cnt+=1;cols+=len(P);calc.clear()
  jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
  print('full Schur crosscheck grade',n,'blocks',cnt,'charged columns',cols,flush=True)
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
