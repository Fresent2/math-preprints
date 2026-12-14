"""Independent reconstruction using ordinary rational Gelfand--Tsetlin matrices.
No exterior species representation or reduced row test. Every surviving matrix
unit is included after the equations for the diagonal Cartan of the paired
colours. No GL(Q) highest-weight condition is used.
"""
from fractions import Fraction as Q
from itertools import product
from math import prod,lcm,gcd
from collections import defaultdict,Counter
from pathlib import Path
import json,sys,time
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

def inc(d,k,t):
    if t:
        a=d.get(k,0)+t
        if a:d[k]=a
        elif k in d:del d[k]

def add(*terms):
    z={}
    for c,M in terms:
        for k,t in M.items():inc(z,k,t*c)
    return z

def compose(a,b):
    right=defaultdict(list)
    for (i,j),x in b.items():right[i].append((j,x))
    z={}
    for (i,j),x in a.items():
        for k,y in right[j]:inc(z,(i,k),x*y)
    return z

def bracket(a,b):
    return add((1,compose(a,b)),(-1,compose(b,a)))

def patterns(x):
    if len(x)==1:
        yield (x,)
    else:
        for y in product(*(range(b,a+1) for a,b in zip(x,x[1:]))):
            for p in patterns(y):yield p+(x,)

def gt(n,lam):
    x=tuple(lam)+(0,)*(n-len(lam))
    tab=list(patterns(x))
    pos={q:i for i,q in enumerate(tab)}
    d=len(tab)
    E={(i,j):{} for i in range(n) for j in range(n)}
    weights=[]
    for l,P in enumerate(tab):
        vals=[0]+[sum(a) for a in P]
        wt=tuple(y-x for x,y in zip(vals,vals[1:]))
        weights.append(wt)
        for i,t in enumerate(wt):inc(E[i,i],(l,l),t)
        for k in range(1,n):
            xx=P[k-1]
            for i,z in enumerate(xx):
                a=z-i
                bot=prod(a-b+j for j,b in enumerate(xx) if i!=j)
                for sign in (1,-1):
                    yy=xx[:i]+(z+sign,)+xx[i+1:]
                    t=pos.get(P[:k-1]+(yy,)+P[k:])
                    if t is None:continue
                    p=P[k] if sign==1 else (P[k-2] if k>1 else ())
                    top=prod(a-b+j for j,b in enumerate(p))
                    pair=(k-1,k) if sign==1 else (k,k-1)
                    inc(E[pair],(t,l),-sign*Q(top,bot))
    for k in range(1,n):
        for i in range(n-k):
            j=i+k
            if k>1:
                E[i,j]=bracket(E[i,j-1],E[j-1,j])
                E[j,i]=bracket(E[j,j-1],E[j-1,i])
            assert bracket(E[i,j],E[j,i])==add((1,E[i,i]),(-1,E[j,j]))
    return E,weights

def integral(a):
    if not a:return {}
    den=lcm(*(c.denominator for c in a.values()))
    z={k:int(den*c) for k,c in a.items()}
    g=gcd(*z.values())
    if z[min(z)]<0:g=-g
    return {k:c//g for k,c in z.items()}

def pivot_add(piv,a):
    a=integral(a)
    while a:
        i=min(a)
        if i not in piv:
            piv[i]=a
            return
        b=piv[i]
        if len(b)==1:del a[i]
        else:
            k=a[i]
            x=b[i]
            for j,t in a.items():a[j]=t*x
            for j,t in b.items():inc(a,j,-k*t)
            if len(a)>1 and abs(a[min(a)]).bit_length()>60:a=integral(a)

def recover(piv,n):
    vals=[]
    for a in range(n):
        if a not in piv:
            x={a:1}
            for i in sorted(piv,reverse=True):
                p=piv[i]
                t=sum(c*x[j] for j,c in p.items() if j in x)
                if t:x[i]=-Q(t,p[i])
            vals.append(integral(x))
    return vals

def sparse_null(rows,n):
    piv={}
    for a in rows:pivot_add(piv,a)
    return recover(piv,n)

def first(E,weights,n,r):
    groups=defaultdict(list)
    for i,w in enumerate(weights):
        groups[tuple(x+y for x,y in zip(w[:r],w[-r:]))].append(i)
    sector=defaultdict(list)
    for inds in groups.values():
        for a in inds:
            for b in inds:
                sector[sum(weights[a][:r])-sum(weights[b][:r])].append((a,b))
    # Adjacent generators for Delta gl_r and all transfers, in the original basis.
    ops=[add((1,E[i,j]),(1,E[n-r+i,n-r+j])) for i in range(r)
         for j in range(r) if abs(i-j)==1]
    ops.extend(E[i,j] for i in range(n-r) for j in range(r,n) if i<r or j>=n-r)
    bas={}
    stats={}
    for deg,units in sorted(sector.items()):
        piv={}
        for op in ops:
            R=defaultdict(list);L=defaultdict(list)
            for (i,j),t in op.items():
                L[j].append((i,t));R[i].append((j,t))
            eq=defaultdict(dict)
            for k,(a,b) in enumerate(units):
                if k in piv and len(piv[k])==1:continue
                for u,t in L[a]:inc(eq[u,b],k,t)
                for v,t in R[b]:inc(eq[a,v],k,-t)
            for row in sorted(eq.values(),key=len):pivot_add(piv,row)
            if len(piv)==len(units):break
        ns=recover(piv,len(units))
        stats[str(deg)]=[len(units),len(piv),len(ns)]
        if ns:
            bas[deg]=[{units[k]:x for k,x in v.items()} for v in ns]
            assert all(not bracket(G,M) for G in ops for M in bas[deg])
    return bas,stats

def residual(E,n,r,T):
    # Form C T C and C T+T C in auxiliary blocks, then multiply J both ways.
    b=n-r
    ct={(i,j):compose(E[j,i],T) for i in range(n) for j in range(n)}
    res=[{},{}]
    for i in range(n):
        for j in range(n):
            if i>=r and j<b:continue
            for u,v,s in ([(b+i,j,1)] if i<r else [])+([(i,j-b,-1)] if j>=b else []):
                for h in range(n):
                    for pos,x in compose(ct[u,h],E[v,h]).items():
                        inc(res[0],(i,j)+pos,s*x)
                for piece in (ct[u,v],compose(T,E[v,u])):
                    for pos,x in piece.items():inc(res[1],(i,j)+pos,s*x)
    return res

def compress(pairs):
    rows=defaultdict(dict)
    for i,mat in enumerate([p[0] for p in pairs]+[p[1] for p in pairs]):
        for k,t in mat.items():rows[k][i]=t
    piv={}
    for row in rows.values():pivot_add(piv,row)
    l=len(pairs)
    p=[piv[i] for i in sorted(piv)]
    a=sp.Matrix(len(p),2*l,lambda i,j:p[i].get(j,0))
    return a[:,:l],a[:,l:]

def lift(basis,x):
    return integral(add(*[(Q(c),a) for c,a in zip(x,basis) if c]))

def rank(M):
    piv={}
    rows=defaultdict(dict)
    for (i,j),t in M.items():rows[i][j]=t
    for a in rows.values():pivot_add(piv,a)
    return len(piv)

def save(M):
    return [[i,j,int(v)] for (i,j),v in sorted(M.items())]

def analyse(n,r,lam,extra=()):
    A,wt=gt(n,lam)
    bas,stat=first(A,wt,n,r)
    h=max(bas)
    v=sp.Symbol("v")
    roots=defaultdict(dict)
    gen={}
    G=[]
    mats={}
    for j,U in sorted(bas.items()):
        p=compress([residual(A,n,r,T) for T in U]);mats[j]=p
        mat=p[0]+v*p[1]
        sm=smith_normal_form(mat,domain=sp.QQ.poly_ring(v))
        polys=[sp.Poly(sm[i,i],v).monic() for i in range(min(sm.shape)) if sm[i,i]!=0]
        gen[j]=len(U)-len(polys)
        for pol in polys:
            rs=sp.roots(pol.as_expr(),v)
            assert sum(rs.values())==pol.degree() and all(x==1 for x in rs.values())
            for t in rs:
                roots[t][j]=roots[t].get(j,0)+1
        G.append(dict(j=j,dim=len(U),nonunit=[str(sp.factor(q.as_expr())) for q in polys if q.degree()],
                      A=p[0].tolist(),B=p[1].tolist()))
    check={}
    mwt=[sum(u[:r])-sum(u[-r:]) for u in wt]
    bot={k for k,w in enumerate(mwt) if w==-h}
    top={k for k,w in enumerate(mwt) if w==h}
    for t in sorted(set(roots)|set(map(sp.Rational,extra))):
        byj={}
        for j,U in bas.items():
            x,y=mats[j]
            ns=(x+t*y).nullspace()
            assert len(ns)==gen[j]+roots.get(t,{}).get(j,0)
            if not ns:continue
            out=[]
            for q in ns:
                M=lift(U,q)
                a,b=residual(A,n,r,M)
                assert not add((1,a),(Q(t),b))
                out.append(dict(entries=save(M),ranks=[rank(M),rank({k:v for k,v in M.items() if k[1] in bot}),
                                              rank({k:v for k,v in M.items() if k[0] in top})]))
            byj[j]=out
        check[str(t)]=byj
    return dict(N=n,r=r,shape=lam,dimension=len(wt),cartan=stat,weights=wt,
                bottom=sorted(bot),top=sorted(top),pencils=G,solutions=check,
                first=[len(bas.get(j,[])) for j in range(h+1)],generic_dimension=sum(gen.values()),
                roots={str(t):f for t,f in sorted(roots.items())})

if __name__=='__main__':
    n,r,*lam=map(int,sys.argv[1:])
    z=analyse(n,r,lam)
    print(z['first'],z['roots'])
    for t,j in z['solutions'].items():
        print(t,{d:[m['ranks'] for m in G] for d,G in j.items()})

