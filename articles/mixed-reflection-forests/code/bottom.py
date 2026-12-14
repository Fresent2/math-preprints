"""A second general-width method using only restrictions to the bottom.
GT coordinates for F, generation from a lowest vector and exact block
covariance. A quadratic Casimir projects the outer tensor onto its invariant line.
Indices are 0-based. J pairs i with N-1-i.
"""
from collections import defaultdict,Counter
from fractions import Fraction as Q
from check_gt import gt,inc,add,compose,bracket,integral,lift,compress,sparse_null,rank
from duality import parts,dim,spectra

def rows_of(E):
    out={}
    for k,M in E.items():
        D=defaultdict(list)
        for (i,j),c in M.items():D[j].append((i,c))
        out[k]=D
    return out

def apply(L,u):
    v={}
    for j,x in u.items():
        for i,y in L.get(j,[]):inc(v,i,x*y)
    return v

def vectors(L,indices,rev):
    eq=defaultdict(dict)
    for k,x in enumerate(indices):
        for i in range(len(rev)-1):
            u={x:1}
            for b in range(rev[i+1]-rev[i]+1):
                u=apply(L[i,i+1],u)
                if not u:break
            for z,t in u.items():eq[i,z][k]=t
    return [{indices[j]:a for j,a in q.items()} for q in sparse_null(eq.values(),len(indices))]

def restrict(L,levi,lo,t,bot):
    # The same operations on the bottom vectors and their images.
    todo=[({lo:1},t)]
    piv={}
    while todo:
        u,v=todo.pop()
        while u:
            j=min(u)
            if j not in piv:break
            x=u[j]
            a,b=piv[j]
            u=add((1,u),(-x,a))
            v=add((1,v),(-x,b))
        if not u:
            assert not v
            continue
        j=min(u)
        y=Q(1,u[j])
        u=add((y,u));v=add((y,v))
        piv[j]=(u,v)
        for op in levi:
            z=apply(L[op],u);w=apply(L[op],v)
            if z:todo.append((z,w))
            else:assert not w
    assert piv.keys()==bot
    columns={}
    for j in sorted(bot,reverse=True):
        u,v=piv[j]
        for k,x in u.items():
            if k!=j:v=add((1,v),(-x,columns[k]))
        columns[j]=v
    return integral({(i,j):x for j,c in columns.items() for i,x in c.items()})

def couple(T,E,n,delta):
    if len(delta)==1:return T
    if len(delta)>2:
        r=len(delta)
        h=delta[0]-delta[-1]
        if not h:return T
        G={(i,j):add((1,E[i,j]),(1,E[n-1-i,n-1-j])) for i in range(r) for j in range(r)}
        values={sum((d-h)*(d-h+r-1-2*i) for i,d in enumerate(weight))
                for weight in parts(r*h,r,2*h)}
        assert 0 in values
        values.remove(0)
        for a in sorted(values):
            if all(not bracket(M,T) for (i,j),M in G.items() if abs(i-j)==1):break
            action=add(*[(1,bracket(M,bracket(G[j,i],T))) for (i,j),M in G.items()])
            T=integral(add((a,T),(-1,action)))
        assert T and all(not bracket(M,T) for M in G.values())
        return T
    m=delta[0]-delta[1]
    val=T
    for a in range(m):
        u=bracket(E[1,0],bracket(E[n-1,n-2],T))
        T=add((Q(-1,(a+1)*(m-a)),u))
        val=add((1,val),(1,T))
    val=integral(val)
    for i,j in [(0,1),(1,0)]:
        assert not bracket(add((1,E[i,j]),(1,E[n-1-i,n-1-j])),val)
    return val

def residual(E,n,r,T,bot):
    # [J,(C+v) T (C+v)] on V tensor the bottom.
    group=[0]*r+[1]*(n-2*r)+[2]*r
    right={}
    for j,k in E:
        if group[j]<group[k]:P=compose(E[j,k],T)
        elif group[j]>group[k]:P={}
        else:P=compose(T,{p:x for p,x in E[j,k].items() if p[1] in bot})
        right[j,k]=P
    A={};B={}
    for i in range(n):
        for j in range(n):
            for u,v,x in ([(n-1-i,j,1)] if i<r else [])+([(i,n-1-j,-1)] if j>=n-r else []):
                for k in range(n):
                    if right[v,k]:
                        for p,t in compose(E[k,u],right[v,k]).items():inc(A,(i,j)+p,x*t)
                for P in (compose(E[v,u],T),right[v,u]):
                    for p,t in P.items():inc(B,(i,j)+p,x*t)
    return A,B

def compute(n,r,shape,trace=False,keep=False):
    assert 1<=r and 2*r<=n and len(shape)<=n
    lam=tuple(shape)+(0,)*(n-len(shape));rev=lam[::-1]
    w=lam[0]-lam[-1]
    m=n-2*r
    h=sum(lam[:r])-sum(lam[-r:])
    E,weights=gt(n,lam);L=rows_of(E)
    bywt=defaultdict(list)
    for i,a in enumerate(weights):bywt[a].append(i)
    lo,=bywt[rev]
    bot={i for i,a in enumerate(weights) if sum(a[:r])-sum(a[n-r:])==-h}
    assert len(bot)==dim(lam[:r])*dim(lam[r:n-r])*dim(lam[n-r:])
    levi=[(i,i+1) for i in range(n-1) if i+1 not in [r,n-r]]
    sectors=[];first=Counter();gen=0;roots=defaultdict(Counter)
    for j in range(h+1):
        all_d=tuple(parts(j,r,w))
        for b in parts(m*w,m,2*w):
            eta=tuple(a-w for a in b)
            ext=max(eta[0],-eta[-1]) if m else 0
            basis=[];labels=[]
            for delta in all_d:
                if delta[-1]<ext:continue
                gamma=delta+eta+tuple(-i for i in delta[::-1])
                target=tuple(x+y for x,y in zip(gamma,rev))
                indices=bywt.get(target)
                if not indices:continue
                for t in vectors(L,indices,rev):
                    T=restrict(L,levi,lo,t,bot)
                    S=couple(T,E,n,delta)
                    assert S
                    basis.append(S);labels.append(delta)
            if not basis:continue
            if trace:print('sector',j,eta,len(basis),flush=True)
            assert not sparse_null(({i:T.get(k,0) for i,T in enumerate(basis) if k in T}
                        for k in set().union(*(q.keys() for q in basis))),len(basis))
            A,B=compress([residual(E,n,r,T,bot) for T in basis])
            free,rs=spectra(A,B,j==h)
            d=dim(eta);gen+=free*d;first[j]+=len(labels)*d
            bs={}
            for t,k in rs.items():
                roots[str(t)][j]+=int(k)*d
                ns=(A+t*B).nullspace()
                assert len(ns)==k
                bs[str(t)]=[rank(lift(basis,z)) for z in ns]
            out=dict(j=j,eta=eta,copies=len(basis),degree=d,free=free,delta=labels,
                     roots={str(t):int(q) for t,q in rs.items()},A=A.tolist(),B=B.tolist(),
                     bottom_ranks=bs)
            if keep:out['basis']=basis
            sectors.append(out)
    assert gen==dim(lam[r:n-r])**2
    return dict(N=n,r=r,shape=shape,dimension=len(weights),bottom_size=len(bot),sectors=sectors,
                first=[first[j] for j in range(h+1)],roots=dict(roots),generic_dimension=gen,
                method='lowest vector, Levi restriction, full auxiliary rows on the bottom')

if __name__=='__main__':
    import sys,json
    n,r,*shape=map(int,sys.argv[1:])
    z=compute(n,r,shape)
    print(z['dimension'],z['bottom_size'],z['first'],z['roots'])
