"""Construct the polynomial sequence by a partial trace, then check *all*
coefficients of the original recursion, including the last zero."""
from math import factorial
from fractions import Fraction as Q
from collections import Counter
import sympy as s
from check_gt import gt,inc,compose,add,bracket,residual,rank
from sanity import eye
import columns

def chain_record(n,r,lam):
    E,wt=gt(n,lam)
    d=len(wt)
    ll=tuple(lam)+(0,)*(n-len(lam))
    h=sum(ll[:r])-sum(ll[-r:])
    v=s.Symbol('v')
    ident=eye(d)
    J=add(*[(1,E[i,n-r+i]) for i in range(r)])
    K=[ident]
    Power=ident
    rec=[]
    prev=Counter()
    for j in range(h+1):
        assert K[-1]==Power
        gcd=None
        positions=set().union(*(M.keys() for M in K))
        assert all(sum(wt[a][:r])-sum(wt[b][:r])==j for a,b in positions)
        for a,b in sorted(positions):
            if gcd is not None and gcd.degree()==0:break
            P=s.Poly.from_list([s.Rational(m.get((a,b),0)) for m in K[::-1]],v,domain=s.QQ)
            gcd=P if gcd is None else s.gcd(gcd,P)
        g=gcd.monic()
        roots=s.roots(g.as_expr(),v)
        assert sum(roots.values())==g.degree()
        ords=Counter({str(t):int(k) for t,k in roots.items()})
        assert not (prev-ords) and all(dif==1 for dif in (ords-prev).values())
        leading={}
        for t in ords-prev:
            z=Q(s.Rational(t))
            from math import comb
            V=add(*[(comb(i,prev[t])*z**(i-prev[t]),q)
                        for i,q in enumerate(old) if i>=prev[t]])
            A,B=residual(E,n,r,V)
            assert V and not add((1,A),(z,B))
            leading[t]=rank(V)
        rec.append(dict(j=j,monic_gcd=str(s.factor(g.as_expr())),orders=dict(ords),
                        preceding_jump_ranks=leading))
        prev=ords
        # Coefficients of [J,S K_j S] from the full auxiliary residual
        Y=[{} for a in range(j+2)]
        for i,M in enumerate(K):
            for c,p in enumerate(residual(E,n,r,M)):
                for k,t in p.items():inc(Y[i+c],k,t)
        old=K
        K=[]
        for P in Y:
            M={}
            for (a,b,i,k),z in P.items():
                if a==b and a<r:inc(M,(i,k),Q(z,2*j+2))
            for a in range(n):
                for b in range(n):
                    for (i,k),z in bracket(E[b,a],M).items():inc(P,(a,b,i,k),-2*z)
            assert not P
            K.append(M)
        Power=add((Q(1,j+1),compose(Power,J)))
    assert not any(K)
    if ll[0]-ll[-1]<=2:
        result=columns.closed(n,r,lam)
        assert sum(prev.values())==h-result['z']
        assert sorted((t,p['j']-1) for p in rec for t in p['preceding_jump_ranks'])==sorted((e['v'],e['j']) for e in result['records'])
    return rec

def run(models):
    labels=['4_2_21','4_2_22','4_2_211','4_2_31','4_2_3311','5_2_32','5_2_221',
            '6_2_222','6_3_221','6_3_222','6_3_2211','6_3_21111','4_1_22','6_1_211']
    return {k:chain_record(models[k]['N'],models[k]['r'],models[k]['shape']) for k in labels}

