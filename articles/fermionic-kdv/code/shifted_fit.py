"""Exact jets for branches isolated by (kappa,J_diag), followed by shifted-weight fits.
Fits are evidence, not a universal polynomiality proof.
"""
from row_coefficients import parts,matrix,kap,jdiag
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
import sympy as S
import argparse

@lru_cache(None)
def beta(s):
    return F((S.Rational(1,2**(s-1))-1)*S.bernoulli(s)/factorial(s)) if s>=2 else F(1) if s==0 else F(0)
@lru_cache(None)
def q(p,s):
    return beta(s)+sum(F((2*r-2*i-1)**(s-1)-(-2*i-1)**(s-1),2**(s-1)*factorial(s-1)) for i,r in enumerate(p))

def jets(n,M,prime=0):
    ps,rows=matrix(n);d=len(ps);ks=[kap(x) for x in ps];js=[jdiag(x) for x in ps]
    groups={}
    for i,k in enumerate(ks):groups.setdefault(k,[]).append(i)
    mod=(lambda a:a%prime) if prime else (lambda a:a)
    inv=lambda a:pow(a,-1,prime) if prime else F(1,a)
    for i,p in enumerate(ps):
        same=groups[ks[i]];res=[j for j in same if j!=i]
        if any(js[j]==js[i] for j in res):continue
        other=[j for j in range(d) if ks[j]!=ks[i]]
        den={j:inv(ks[i]-ks[j]) for j in other};rd={j:inv(js[i]-js[j]) for j in res}
        vec=[0]*d;vec[i]=1;vs=[vec];es=[ks[i]]
        for m in range(1,M+1):
            w=vs[-1];y=[mod(sum(a*w[j] for j,a in row)) for row in rows];e=y[i];es.append(e)
            if m==M:break
            v=[0]*d
            for j in other:v[j]=mod(den[j]*(y[j]-sum(es[l]*vs[m-l][j] for l in range(1,m+1))))
            for j in res:
                v[j]=mod(rd[j]*(sum(a*v[h] for h,a in rows[j] if ks[h]!=ks[i])-sum(es[l]*vs[m+1-l][j] for l in range(2,m+1))))
            vs.append(v)
        vals=[mod(e*inv(2*6**m)) for m,e in enumerate(es)]
        if M:vals[1]=mod(vals[1]+inv(2880))
        yield p,vals

def feat(p,weight):
    from math import prod
    return [prod(q(p,s) for s in mon) for mon in parts(weight) if min(mon)>=2]

def modrat(x,P):return x.numerator*pow(x.denominator,-1,P)%P

def run(M=8,train=8,check=14):
    data=[]
    for n in range(train+1):data.extend(jets(n,M));print('exact training grade',n,len(data),flush=True)
    polys={}
    for m in range(M+1):
        b=[mon for mon in parts(m+3) if min(mon)>=2]
        X=S.Matrix([feat(p,m+3) for p,_ in data]);Y=S.Matrix([es[m] for _,es in data]);rk=X.rank()
        if rk<len(b):print('underdetermined',m,rk,len(b),flush=True);continue
        sol=list(S.linsolve((X,Y)))
        if not sol:print('INCONSISTENT',m,flush=True);continue
        c=[F(x) for x in sol[0]];polys[m]=c;print('order',m,'basis',b,'coefficients',[str(x) for x in c],flush=True)
    P=1000003;cnt=0
    for n in range(train+1,check+1):
        for p,es in jets(n,M,P):
            for m,c in polys.items():
                assert sum(modrat(a,P)*modrat(b,P) for a,b in zip(c,feat(p,m+3)))%P==es[m],(n,p,m)
            cnt+=1
        print('modular holdout grade',n,'branches',cnt,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--order',type=int,default=10);ap.add_argument('--train',type=int,default=8);ap.add_argument('--check',type=int,default=14);a=ap.parse_args();run(a.order,a.train,a.check)
