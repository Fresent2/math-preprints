"""Exact multiplicity formula. No matrix units of End(F) are enumerated.
Sites are ordered A_1,...,A_r,B_1,...,B_r, then Q in descending height.
Tensor rows of Q of identical exterior degree are multiplied in Sym.
All sparse coordinates are integral up to individual vector scales.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from math import prod, gcd, lcm
from itertools import combinations
import sympy as sp

def dim(x):
    return int(prod(Fraction(x[i]-x[j]+j-i,j-i)
                    for j in range(len(x)) for i in range(j)))

def trans(x,w):
    return tuple(sum(a>i for a in x) for i in range(w))

def parts(n,k,w):
    if n<0 or n>k*w: return
    if not k:
        yield ()
    elif not n:
        yield (0,)*k
    else:
        for d in range(min(n,w),(n+k-1)//k-1,-1):
            for z in parts(n-d,k-1,d):
                yield (d,)+z

def put(a,i,c):
    if c:
        y=a.get(i,0)+c
        if y: a[i]=y
        else: del a[i]

def add(a,b,c=1):
    if c:
        for i,x in b.items(): put(a,i,c*x)
    return a

def mul(a,c):
    return {i:x*c for i,x in a.items()} if c else {}

def norm(a):
    if not a: return a
    p=min(a)
    d=gcd(*a.values())
    if a[p]<0:d=-d
    return a if d==1 else {i:x//d for i,x in a.items()}

def echelon(vs,dependencies=False):
    """Fraction-free independent columns or full column relations."""
    basis={}
    rel=[]
    for i,u in enumerate(vs):
        a=dict(u)
        b={i:1} if dependencies else {}
        while a:
            p=min(a)
            if p not in basis:
                if not dependencies:a=norm(a)
                basis[p]=(a,b)
                break
            x,y=basis[p]
            d=gcd(a[p],x[p])
            m,k=x[p]//d,-a[p]//d
            a=add(mul(a,m),x,k)
            if dependencies:b=add(mul(b,m),y,k)
        if not a and dependencies:rel.append(norm(b))
    return rel if dependencies else [a for a,b in basis.values()]

def comb(seq,q):
    out={}
    for i,c in q.items():add(out,seq[i],c)
    return out

def ortho(vs):
    out=[]
    for u in vs:
        a=dict(u)
        for v,dd in out:
            z=sum(c*a.get(i,0) for i,c in v.items())
            if z:a=norm(add(mul(a,dd),v,-z))
        if a:
            a=norm(a)
            out.append((a,sum(c*c for c in a.values())))
    return out

@cache
def one(mask,i,j):
    """c^*_i c_j on an exterior monomial."""
    if not (mask>>j&1):return None
    if i==j:return mask,1
    if mask>>i&1:return None
    k=mask^(1<<j)
    parity=((k&((1<<j)-1)).bit_count()+(k&((1<<i)-1)).bit_count())%2
    return k^(1<<i),1-2*parity

def rowlower(v,i,r,l):
    o={}
    for state,c in v.items():
        for s in range(l):
            a=one(state,(i+1)*l+s,i*l+s)
            if a:put(o,a[0],c*a[1])
    return o

def unpack(state,r,l):
    return tuple((state>>(i*l))&((1<<l)-1) for i in range(r))

def reverse_hodge(state,size,l):
    # star on wedge of all rows, followed by species reversal
    q=0
    a=state
    j=0
    while a:
        b=(a&-a).bit_length()-1
        q+=b-j
        a^=1<<b
        j+=1
    out=0
    for i in range(size//l):
        b=0
        for x in range(l):
            if not state>>(i*l+x)&1:
                out|=1<<(i*l+l-1-x)
                b+=1
        q+=b*(b-1)//2
    return out,1-2*(q%2)

@cache
def outer(delta,w):
    """Diagonal identity of one outer irreducible times Hodge dual."""
    l=2*w
    r=len(delta)
    top=sum(((1<<(w+d))-1)<<(l*i) for i,d in enumerate(delta))
    pool={delta:[{top:1}]}
    allv=[]
    while pool:
        follow=defaultdict(list)
        for wt,vs in pool.items():
            for a,nm in ortho(vs):
                allv.append((a,nm))
                for i in range(r-1):
                    v=rowlower(a,i,r,l)
                    if v:
                        b=list(wt); b[i]-=1; b[i+1]+=1
                        follow[tuple(b)].append(v)
        pool=follow
    assert len(allv)==dim(delta)
    den=lcm(*(nm for a,nm in allv))
    z={}
    for a,nm in allv:
        for x,c in a.items():
            for y,d in a.items():
                k,s=reverse_hodge(y,r*l,l)
                put(z,unpack(x,r,l)+unpack(k,r,l),c*d*s*(den//nm))
    return norm(z)

def seed(delta,eta,w):
    q=tuple((1<<(w+a))-1 for a in eta)
    return {i+q:c for i,c in outer(delta,w).items()}

def act(u,i,j,r,site=None):
    """Species matrix unit. Symmetric encoding only on equal Q rows."""
    o={}
    for a,c in u.items():
        for k in (range(len(a)) if site is None else [site]):
            d=one(a[k],i,j)
            if d:
                b=a[:k]+(d[0],)+a[k+1:]
                if k>=2*r and i!=j:
                    lo=k
                    while lo>2*r and a[lo-1].bit_count()==a[k].bit_count():lo-=1
                    hi=k+1
                    while hi<len(a) and a[hi].bit_count()==a[k].bit_count():hi+=1
                    b=b[:lo]+tuple(sorted(b[lo:hi]))+b[hi:]
                put(o,b,c*d[1])
    return o

def highest(delta,eta,w,target):
    r=len(delta)
    p=trans(tuple(w+i for i in delta+eta+tuple(-d for d in delta[::-1])),2*w)
    gap=tuple(sum(p[:i])-sum(target[:i]) for i in range(1,2*w))
    if min(gap)<0:return []
    cur={gap:[seed(delta,eta,w)]}
    for z in range(sum(gap)):
        after=defaultdict(list)
        for g,vs in cur.items():
            for i,b in enumerate(g):
                if b:
                    h=list(g);h[i]-=1
                    for a in vs:
                        u=act(a,i+1,i,r)
                        if u:after[tuple(h)].append(u)
        cur={g:echelon(vs) for g,vs in after.items()}
        if not cur:return []
    cand=next(iter(cur.values()))
    # Each simple positive generator in either block
    images=[{(i,k):c for i in range(2*w-1) if i!=w-1
             for k,c in act(v,i,i+1,r).items()} for v in cand]
    return [norm(comb(cand,q)) for q in echelon(images,True)]

def residual(u,w,r):
    """The single diagonal check. Return the constant and v coefficients."""
    b={}
    for a,c in u.items():
        low=(1<<w)-1
        z=lambda x: (x&low).bit_count()-(x>>w).bit_count()
        put(b,a,c*(z(a[0])-z(a[r])))
    a=mul(b,w)
    for x in range(w):
        for y in range(w,2*w):
            k=act(u,x,y,r)
            add(a,act(k,y,x,r,0),1)
            add(a,act(k,y,x,r,r),-1)
    return a,b

def reduce_rows(rowmaps):
    rows=defaultdict(dict)
    for i,u in enumerate(rowmaps):
        for k,c in u.items(): rows[k][i]=c
    return echelon(rows.values())

def matrix(pairs):
    l=len(pairs)
    rows=reduce_rows([z[0] for z in pairs]+[z[1] for z in pairs])
    m=sp.Matrix(len(rows),2*l,lambda i,j:rows[i].get(j,0))
    return m[:,:l],m[:,l:]

def spectra(a,b,istop):
    from sympy.matrices.normalforms import smith_normal_form
    v=sp.Symbol('v')
    mat=a+v*b
    sn=smith_normal_form(mat,domain=sp.QQ.poly_ring(v))
    pol=[sp.Poly(sn[i,i],v).monic() for i in range(min(sn.shape)) if sn[i,i]]
    roots=Counter()
    for p in pol:
        if p.degree()>0:
            root=sp.roots(p.as_expr(),v)
            assert sum(root.values())==p.degree() and all(c==1 for c in root.values())
            assert all((2*t).is_integer for t in root)
            roots.update(root)
    if istop:assert not roots
    else:assert len(pol)==b.rank()==a.cols
    return a.cols-len(pol),dict(sorted(roots.items()))

def sectors(n,r,lam,keep=False):
    assert len(lam)<=n and 1<=r<=n//2
    m=n-2*r
    ll=tuple(lam)+(0,)*(n-len(lam))
    sh=tuple(x-ll[-1] for x in ll)
    w=sh[0]
    height=sum(sh[:r])-sum(sh[-r:])
    if not w:
        yield dict(j=0,eta=(0,)*m,delta=[(0,)*r],copies=1,degree=1,free=1,roots={},A=[],B=[])
        return
    c=trans(sh,w)
    goal=c+tuple(n-y for y in c[::-1])
    for j in range(height+1):
        dlist=list(parts(j,r,w))
        for pp in parts(m*w,m,2*w):
            eta=tuple(x-w for x in pp)
            ext=max(eta[0],-eta[-1]) if m else 0
            vs=[];ds=[]
            for d in dlist:
                if d[-1]<ext:continue
                hv=highest(d,eta,w,goal)
                vs.extend(hv)
                ds.extend([d]*len(hv))
            if vs:
                a,b=matrix([residual(x,w,r) for x in vs])
                a+=ll[-1]*b
                free,roots=spectra(a,b,j==height)
                out=dict(j=j,eta=eta,delta=ds,copies=len(ds),degree=dim(eta),
                         free=free,roots={str(z):int(q) for z,q in roots.items()},
                         A=a.tolist(),B=b.tolist())
                if keep:out['vectors']=vs
                yield out

def compute(n,r,lam):
    result=list(sectors(n,r,lam))
    first=Counter();gen=Counter();jumps=defaultdict(Counter)
    for c in result:
        j=c['j']; dimq=c['degree']
        first[j]+=dimq*c['copies']
        gen[j]+=dimq*c['free']
        for t,k in c['roots'].items():jumps[t][j]+=dimq*k
    ll=tuple(lam)+(0,)*(n-len(lam))
    q=dim(ll[r:n-r])
    assert sum(gen.values())==q*q
    return dict(N=n,r=r,shape=lam,dimension=dim(ll),generic_dimension=q*q,
                first=[first[j] for j in range(max(first)+1)],roots=dict(jumps),sectors=result)

if __name__=='__main__':
    import sys
    n,r,*lam=map(int,sys.argv[1:])
    print(compute(n,r,lam))

