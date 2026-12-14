"""Ranks with arbitrary top and invariant lower components.
All solutions are covered when m<=1, or if all surviving middle
spaces have dimension one. For higher seed ranks with more directions
an explicit exception is raised if a support needs several parameters.
"""
from itertools import combinations
from fractions import Fraction as Q
from collections import defaultdict
from bottom import compute,gt,apply,rows_of,add,integral,lift,rank
from check_gt import residual,save
from pierione import Z
from projective import line
from arcs import formula
from duality import dim
import sympy as s

def extend(E,w,r,bot,T):
    # The map is known only on bottom columns. Intertwine every generator
    # of the strictly increasing three-block algebra to recover its values.
    n=len(w[0]);m=n-2*r
    cols=defaultdict(dict)
    for (i,j),x in T.items():cols[j][i]=x
    if m:ops=[(i,j) for i in range(r) for j in range(r,n-r)]+[(i,j) for i in range(r,n-r) for j in range(n-r,n)]
    else:ops=[(i,j) for i in range(r) for j in range(r,n)]
    L=rows_of({x:E[x] for x in ops})
    piv={};todo=[({j:1},cols[j]) for j in sorted(bot)]
    while todo:
        a,b=todo.pop()
        while a:
            i=min(a)
            if i not in piv:break
            x=a[i];y,z=piv[i]
            a=add((1,a),(-x,y));b=add((1,b),(-x,z))
        if not a:
            assert not b
            continue
        i=min(a)
        d=Q(1,a[i]);a=add((d,a));b=add((d,b))
        piv[i]=(a,b)
        for op in L.values():
            v=apply(op,a);u=apply(op,b)
            if v:todo.append((v,u))
            else:assert not u
    assert len(piv)==len(w)
    final={}
    for j in range(len(w)-1,-1,-1):
        a,b=piv[j]
        for i,c in a.items():
            if i!=j:b=add((1,b),(-c,final[i]))
        final[j]=b
    return integral({(i,j):c for j,a in final.items() for i,c in a.items()})

def reconstruct(E,w,r,source,t,q,z,bot,top):
    n=len(w[0]);order=list(range(n-r))+list(range(n-1,n-r-1,-1))
    std={(i,j):E[order[i],order[j]] for i in range(n) for j in range(n)}
    U=[];directions=[]
    for d in source['sectors']:
        if any(d['eta']) or str(t) not in d['roots']:continue
        a,b=map(s.Matrix,[d['A'],d['B']])
        ns=(a+s.Rational(t)*b).nullspace()
        assert len(ns)==d['roots'][str(t)]
        for c in ns:
            B=lift(d['basis'],c)
            assert rank(B)==q*z,(t,d['j'],rank(B),q*z)
            T=extend(E,w,r,bot,B)
            x,y=residual(std,n,r,T)
            assert not add((1,x),(t,y))
            size=rank(T)
            assert size>=2*q*z+len(source['first'])-d['j']-2
            assert rank({p:x for p,x in T.items() if p[0] in top})==q*z
            U.append((d['j'],T))
            directions.append(dict(grade=d['j'],bottom_rank=rank(B),rank=size,entries=save(T)))
    return U,directions

def all_scalar(U):
    seen=[];ranks=set()
    for k in range(1,len(U)+1):
        for S in combinations(range(len(U)),k):
            if k==1:
                ranks.add(rank(U[S[0]][1]));continue
            p=S[0]
            q=next((i for i in S if U[i][0]!=U[p][0]),None)
            fixed=[p] if q is None else [p,q]
            var=sorted(set(S)-set(fixed))
            if len(var)>1:raise ValueError("support needs more than one free ratio")
            base=add(*[(1,U[j][1]) for j in fixed])
            if not var:
                size=rank(base);ranks.add(size)
                seen.append(dict(fixed=fixed,rank=size));continue
            result=line(base,U[var[0]][1])
            ranks.update(result['attainable'])
            seen.append(dict(fixed=fixed,variable=var[0],smith=result))
    return seen,ranks

def scalar(n,r,shape,parameters=None,keep=True):
    assert 0<2*r<=n
    z=compute(n,r,shape,keep=True)
    E,w=gt(n,shape)
    h=len(z['first'])-1
    bot={i for i,a in enumerate(w) if sum(a[:r])-sum(a[n-r:])==-h}
    top={i for i,a in enumerate(w) if sum(a[:r])-sum(a[n-r:])==h}
    lam=tuple(shape)+(0,)*(n-len(shape))
    q=dim(lam[r:n-r])
    out={}
    times=sorted(map(Q,z['roots'])) if parameters is None else list(map(Q,parameters))
    for t in times:
        cr=rank(Z(lam[:r],lam[-r:],t))
        U,directions=reconstruct(E,w,r,z,t,q,cr,bot,top)
        if not keep:
            for d in directions:del d['entries']
        slices,ranks=all_scalar(U)
        ranks.update(cr*j for j in range(q+1))
        if (2*t).denominator==1:
            a=formula(n,r,shape,int(-2*t))
            assert len(a['records'])==len(U)
            assert sorted(c['j'] for c in a['records'])==sorted(j for j,T in U)
            complete=len(U)==a['delta']
        else:complete=True
        out[str(t)]=dict(colour_rank=cr,directions=directions,slices=slices,ranks=sorted(ranks),
                      scope='all' if complete else 'invariant lower components and arbitrary top')
    return dict(N=n,r=r,shape=shape,dimension=len(w),bottom_size=len(bot),h=h,q=q,parameters=out)

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('N',type=int);p.add_argument('r',type=int)
    p.add_argument('partition',nargs='*',type=int)
    p.add_argument('--v',type=Q)
    a=p.parse_args()
    z=scalar(a.N,a.r,a.partition,[a.v] if a.v is not None else None,keep=False)
    print(json.dumps(z,indent=2))

