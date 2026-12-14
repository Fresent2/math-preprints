"""Candidate fifth-content polynomial from exact jets; not an all-grade proof.
Independent validation at further grades and at the first p0..p4 collisions.
"""
from fifth_moments import Neutral
from neutral_schur import partitions,content
from collections import defaultdict
from fractions import Fraction as F
import sympy as S
import sys

def features(p):
 n=sum(p);a,b,c,d,e=[sum(x**r for x in content(p)) for r in range(1,6)]
 return [e,n*c,c,a*b,n*n*a,n*a,a]

def run(N=12,kind='wznw'):
 X=[];Y=[];checks=0;solution=None
 for n in range(N+1):
  c=Neutral(n,0,kind);groups=defaultdict(list)
  for p in partitions(n):groups[c.moments(c.bits(p))[:3]].append(p)
  for ps in groups.values():
   if len(ps)>1:continue
   p=ps[0];w=c.bits(p);t=c.tvec(w);v=c.b4(w,w,t,t)
   row=features(p)
   if solution is None:
    X.append(row);Y.append(v)
    if S.Matrix(X).rank()==len(row):
     mat=S.Matrix(X);sol=list(S.linsolve((mat,S.Matrix(Y))))[0];solution=[F(s) for s in sol];print('fit fixed at grade',n,solution,flush=True)
   else:
    assert sum(a*b for a,b in zip(row,solution))==v,(kind,n,p,v,solution)
    checks+=1
  c.clear();print('grade',n,'holdout',checks,flush=True)
 return solution
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'wznw')
