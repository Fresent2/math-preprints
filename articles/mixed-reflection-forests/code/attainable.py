"""Exact attainable ranks via three ranks on the lower solution space.
This is a terminating algebraic algorithm. Large rank varieties can be costly.
Use arcs.py for the purely combinatorial support and dimensions.
"""
from collections import defaultdict,Counter
from fractions import Fraction as Q
import sympy as s
from check_gt import gt,bracket,compose,add,lift,rank,residual,inc,integral,sparse_null
from bottom import compute
from scalar_rank import extend
from pierione import Z,submodule
from arcs import prepare,formula,orders
from rank_orbits import pieces
from rank_variety import variety
from cup_weights import dimension

def quotient(H):
    # Left reduction modulo the span of the columns of H.
    cols=defaultdict(dict)
    for (i,j),x in H.items():cols[j][i]=x
    piv={}
    for a in cols.values():
        b=dict(a)
        while b:
            i=min(b)
            if i not in piv:
                piv[i]=add((Q(1,b[i]),b))
                break
            b=add((1,b),(-b[i],piv[i]))
    def apply(T):
        d=defaultdict(dict)
        for (i,j),x in T.items():d[j][i]=x
        out={}
        for j,a in d.items():
            while a:
                i=min(a)
                if i in piv:a=add((1,a),(-a[i],piv[i]))
                else:out[i,j]=a.pop(i)
        return out
    assert not apply(H)
    return apply

def lower(n,r,shape,t):
    z=compute(n,r,shape,keep=True)
    E,w=gt(n,shape)
    h=len(z['first'])-1
    bot={i for i,a in enumerate(w) if sum(a[:r])-sum(a[n-r:])==-h}
    top={i for i,a in enumerate(w) if sum(a[:r])-sum(a[n-r:])==h}
    order=list(range(n-r))+list(range(n-1,n-r-1,-1))
    std={(i,j):E[order[i],order[j]] for i in range(n) for j in range(n)}
    assert all(len(E[i,i])<=len(w) for i in range(n))
    root=[E[a+1,a] for a in range(r,n-r-1)]
    seeds=defaultdict(list);heads=[]
    for rec in z['sectors']:
        j=rec['j']
        if j==h:
            if any(rec['eta']):continue
        elif str(t) not in rec['roots']:continue
        A,B=map(s.Matrix,[rec['A'],rec['B']])
        if not rec['A']:A=B=s.zeros(0,len(rec['basis']))
        ns=(A+s.Rational(t)*B).nullspace()
        assert len(ns)==(1 if j==h else rec['roots'][str(t)])
        for a in ns:
            T=lift(rec['basis'],a)
            if j==h:
                assert all(i in top for i,k in T)
                heads.append(T)
            else:seeds[j].append(extend(E,w,r,bot,T))
    H,=heads
    def test(T):
        a,b=residual(std,n,r,T)
        assert not add((1,a),(t,b))
    test(H)
    bases={}
    for j in seeds:
        ops=submodule(seeds[j],root)
        assert len(ops)==z['roots'][str(t)][j]
        for T in ops:test(T)
        bases[j]=ops
    return H,bases,bot,top

def three(H,bases,bot,top):
    mod=quotient(H)
    r=rank(H)
    rows={i for i,j in H}
    Qr=quotient({(j,i):t for (i,j),t in H.items()})
    trip=[]
    for j,items in sorted(bases.items()):
        for T in items:
            U={a:x for a,x in T.items() if a[1] not in bot}
            V=mod(T)
            W={a:x for a,x in V.items() if a[1] not in bot}
            # Check the common bottom kernel and common top support separately.
            assert not Qr({(b,a):x for (a,b),x in T.items() if b in bot})
            assert not any(i in top for i,k in V)
            trip.append((U,W,V))
    return trip

def strata(trip):
    if not trip:return {(0,0,0)},1
    if len(trip)==1:return {tuple(rank(t) for t in trip[0]),(0,0,0)},2
    X=s.symbols('x:'+str(len(trip)))
    blocks=[]
    for a in range(3):
        T=add(*[(x,b[a]) for x,b in zip(X,trip)])
        for I,J in pieces(T):
            K=s.Matrix(len(I),len(J),lambda i,j:T.get((I[i],J[j]),0))
            blocks.append((K,tuple(int(a==b) for b in range(3))))
    return variety(blocks,X)

def realize(values,q,z):
    result=set()
    for a,b,c in values:
        assert 0<=b<=min(a,c)
        assert (a-b)%z==0 and (c-b)%z==0 and max(a-b,c-b)<=q*z
        result.update(range(a+c-b,q*z+min(a,c)+1,z))
    return sorted(result)

def solve(n,r,shape,v):
    t=Q(v)
    L,m,h,A,M,B=prepare(n,r,shape)
    q=dimension(L[r:n-r])
    if not r:return dict(v=str(t),dimension=q*q,ranks=list(range(q+1)),scope='all')
    G=dimension(L[:r])*dimension(L[n-r:])
    S=(2*t).denominator==1
    delta=formula(n,r,L,int(-2*t))['delta'] if S else 0
    z=rank(Z(L[:r],L[n-r:],t)) if S and orders(L[:r],L[n-r:],int(-2*t)) else G
    data=dict(v=str(t),dimension=q*q+delta,colour_rank=z,q=q,scope='all')
    if not delta:
        data['ranks']=list(range(0,q*z+1,z))
        return data
    H,bases,bot,top=lower(n,r,shape,t)
    assert sum(map(len,bases.values()))==delta and rank(H)==q*z
    trip=three(H,bases,bot,top)
    values,nodes=strata(trip)
    data.update(ranks=realize(values,q,z),strata=sorted(values),nodes=nodes)
    return data

if __name__=='__main__':
    import json,argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('N',type=int);p.add_argument('r',type=int)
    p.add_argument('partition',type=int,nargs='*')
    p.add_argument('--v',required=True,type=Q)
    a=p.parse_args()
    print(json.dumps(solve(a.N,a.r,a.partition,a.v),indent=2))

