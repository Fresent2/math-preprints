"""Primitive Z(v) and its rank losses for ANY two outer labels of equal length.
Solve the two colour equations exactly. No hypothesis of a simple tensor
product at the parameter of specialization enters the calculation.
"""
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as Q
import sympy as s
from check_gt import gt,add,compose,bracket,compress,sparse_null,lift,rank
from sanity import kron,eye
from catalog import canonical,colour

def colour_pencil(alpha,beta):
    r=len(alpha)
    assert r==len(beta)>0
    E,w=gt(r,alpha);F,y=gt(r,beta)
    p=len(w);q=len(y);d=p*q
    A={(i,j):kron(M,eye(q),q) for (j,i),M in E.items()}
    B={(i,j):kron(eye(p),M,q) for (j,i),M in F.items()}
    wt=[tuple(x+z for x,z in zip(u,h)) for u in w for h in y]
    col=[{(i,j):1} for i in range(d) for j in range(d) if wt[i]==wt[j]]
    eq=defaultdict(dict)
    for (i,j),C in A.items():
        if abs(i-j)!=1:continue
        op=add((1,C),(1,B[i,j]))
        for k,T in enumerate(col):
            for pos,x in bracket(op,T).items():eq[i,j,pos][k]=x
    U=[lift(col,[vec.get(i,0) for i in range(len(col))]) for vec in sparse_null(eq.values(),len(col))]
    def pair(T):
        a={};b={}
        for i,j in A:
            lin=bracket(add((1,B[i,j]),(-1,A[i,j])),T)
            con=add(*[(e,compose(compose(X[i,k],T),Y[k,j])) for k in range(r)
                     for X,Y,e in [(B,A,1),(A,B,-1)]])
            a.update({(i,j)+pos:x for pos,x in con.items()})
            b.update({(i,j)+pos:x for pos,x in lin.items()})
        return a,b
    P,L=compress([pair(T) for T in U])
    return d,U,P,L

@lru_cache(None)
def solve(alpha,beta):
    d,U,P,L=colour_pencil(alpha,beta)
    v=s.Symbol('v')
    mat=P+v*L
    ns=mat.nullspace()
    assert len(ns)==1
    y=[s.cancel(x) for x in ns[0]]
    den=s.lcm([x.as_numer_denom()[1] for x in y])
    g=[s.Poly(s.cancel(x*den),v,domain=s.QQ) for x in y]
    div=s.gcd_list([x.as_expr() for x in g])
    z=[s.Poly(s.cancel(x.as_expr()/div),v,domain=s.QQ) for x in g]
    scale=next(x.LC() for x in z if x)
    z=[s.Poly(x.as_expr()/scale,v) for x in z]
    operator=add(*[(p.as_expr(),a) for p,a in zip(z,U)])
    Z=s.Matrix(d,d,lambda i,j:operator.get((i,j),0))
    det=s.Poly(Z.det(method='domain-ge'),v,domain=s.QQ)
    assert not det.is_zero
    roots=s.roots(det.as_expr(),v)
    assert sum(roots.values())==det.degree()
    drop={}
    for t in sorted(roots):
        assert (2*t).is_integer
        V=lift(U,[p.eval(t) for p in z])
        assert (P+t*L).rank()==len(U)-1 and V
        drop[str(t)]=rank(V)
    return dict(full=d,copies=len(U),degree=int(max(p.degree() for p in z)),rank_drops=drop,
                determinant_monic=str(s.factor(det.monic().as_expr())),
                basis=[[[i,j,str(c)] for (i,j),c in sorted(T.items())] for T in U],
                coordinates=[str(s.factor(p.as_expr())) for p in z])

def run(models):
    result={}
    for k,g in models.items():
        n=g['N'];r=g['r'];x=tuple(g['shape'])+(0,)*(n-len(g['shape']))
        a=solve(x[:r],x[-r:])
        d,q,Z,drop,channels=colour(x,r)
        assert (a['full'],a['degree'],a['rank_drops'])==(d,len(next(iter(channels.values()))),drop)
        result[k]=a
    return result

if __name__=='__main__':
    from catalog import DATA,dump,load
    z=run(load(DATA/'gt.json'))
    dump(DATA/'colours.json',z)
    print('models',len(z),'distinct colour pairs',solve.cache_info().currsize,
          'rank drops',sum(len(a['rank_drops']) for a in z.values()))
