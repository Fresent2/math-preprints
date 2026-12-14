"""Exact checks of the two-scale dispersion and extremal mixed trace formulas.

No numerical eigensolvers. The paper gives all-grade algebraic proofs;
these checks independently exercise the inherited PBW normal ordering.
"""
import sys
from functools import lru_cache
import sympy as S
from perturb import Jets,basis
from kondo import kondo

a,c=S.symbols('a c')

def coeff(M,k):
    return M.applyfunc(lambda x:S.expand(x).coeff(a,k))

def neutral(w):
    return sum(r for r,t in w if t==1)

def low_dispersion(max_n):
    count=0
    for n in range(max_n+1):
        jet=Jets(a,2)
        for q in range(-n,n+1):
            bs,A=jet.block(n,n-q)
            z=[i for i,w in enumerate(bs) if neutral(w)==0]
            if not z: continue
            d=len(bs)
            H=S.diag(*(neutral(w) for w in bs))
            assert coeff(A[0],2)==H
            R=S.diag(*(S.Rational(1,neutral(w)) if neutral(w) else 0 for w in bs))
            C=coeff(A[0],1)+c*coeff(A[1],2)
            D=coeff(A[0],0)+c*coeff(A[1],1)+c*c*coeff(A[2],2)
            assert C.extract(z,z)==S.zeros(len(z))
            eff=(D.extract(z,z)-C.extract(z,range(d))*R*C.extract(range(d),z)).applyfunc(S.expand)
            expected=S.diag(*[S.Rational(2,3)*sum(r*r*(r+(t-1)*c) for r,t in bs[i]) for i in z])
            assert (eff-expected).applyfunc(S.expand)==S.zeros(len(z)),(n,q,eff,expected)
            count+=1
        jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
        print('two-scale dispersion grade',n,'cumulative nonempty charged blocks',count,flush=True)

def pair_compressions(max_n):
    pairs=0
    for n in range(3,max_n+1):
        jet=Jets(a,2)
        bs=[w for w in basis(n) if sum(1-t for r,t in w)==0]
        ids=set(bs)
        @lru_cache(None)
        def col(w,k,which,deg):
            vals=jet.I(n,w) if which=='A' else kondo(jet,n,w)
            out={v:S.expand(cs[k]).coeff(a,deg) for v,cs in vals.items() if v in ids}
            return {v:x for v,x in out.items() if x!=0}
        for r in range(1,(n+1)//2):
            s=n-r
            ws=[((r,0),(s,2)),((r,2),(s,0))]
            C=[col(w,0,'A',1) for w in ws]
            def compute(which,k):
                X=[col(w,k,which,2) for w in ws]
                Y=[col(w,k,which,1) for w in ws]
                M=S.zeros(2)
                for i,w in enumerate(ws):
                    for b,v in enumerate(ws):
                        M[i,b]=Y[b].get(w,0)
                        assert X[b].get(w,0)==0
                        for z,cz in C[b].items():
                            if neutral(z):M[i,b]-=col(z,k,which,2).get(w,0)*cz/neutral(z)
                        for z,cz in X[b].items():
                            if neutral(z):M[i,b]-=col(z,0,'A',1).get(w,0)*cz/neutral(z)
                return M
            M=compute('A',1);N=compute('B',2)
            alpha=S.Rational(2,3)*(s*s-r*r)
            beta=(S.Rational(1,s)-S.Rational(1,r))/2
            assert M==S.diag(alpha,-alpha),(n,r,M)
            assert N==S.diag(beta,-beta),(n,r,N)
            assert S.trace(M*N)==2*alpha*beta
            pairs+=1
            print('pair',r,s,'local',alpha,'Kondo',beta,'mixed trace/a^2',2*alpha*beta,flush=True)
        col.cache_clear();jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
    print('total distinct-frequency pairs checked',pairs,flush=True)

if __name__=='__main__':
    low_dispersion(int(sys.argv[1]) if len(sys.argv)>1 else 5)
    pair_compressions(int(sys.argv[2]) if len(sys.argv)>2 else 9)
