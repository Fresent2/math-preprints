"""The first layer of the transfer theorem using only the original colour
exchange and one-box projections. Exact rational arithmetic. These routines
do not use the mixed equation on F or its solution space.
"""
from fractions import Fraction as Q
from collections import Counter,defaultdict
from functools import lru_cache
import sympy as s
from check_gt import gt,compose,add,integral,inc,bracket,lift,rank
from sanity import eye,kron
from colours import colour_pencil
from duality import dim
from matching import channels,addable

def vector(k):return {k:1}
def matunit(i,j):return {(i,j):1}
def scale(c,M):return {k:x*c for k,x in M.items()} if c else {}

@lru_cache(None)
def aux(lam):
    E,wt=gt(len(lam),lam);d=len(wt)
    C={(i*d+a,j*d+b):c for (j,i),A in E.items() for (a,b),c in A.items()}
    return E,wt,C

@lru_cache(None)
def projector(lam,f):
    E,w,C=aux(lam)
    size=len(w)*len(lam)
    I=eye(size);P=I
    assert f in addable(lam)
    for c in addable(lam):
        if c!=f:P=scale(Q(1,f-c),compose(P,add((1,C),(-c,I))))
    assert compose(P,P)==P
    return P

@lru_cache(None)
def Z(alpha,beta,t):
    d,U,A,B=colour_pencil(alpha,beta)
    u=(A+s.Rational(t)*B).nullspace()
    assert len(u)==1
    return lift(U,u[0])

def exchange_image(rho,t):
    D=dim(rho)
    M=Z(rho,rho,t)
    # Transposition on the second representation alone. Its rank is NOT
    # generally the rank before this operation.
    return {((i//D)*D+j%D,(j//D)*D+i%D):u for (i,j),u in M.items()}

@lru_cache(None)
def fusion(alpha,beta,f,g):
    # Basis order: vector, alpha, beta. The vector is inserted on the beta side.
    da=dim(alpha);db=dim(beta);r=len(alpha)
    Qb=projector(beta,g)
    ig={(i//db*da*db+k*db+i%db,j//db*da*db+k*db+j%db):v
        for (i,j),v in Qb.items() for k in range(da)}
    X=kron(add((1,aux(alpha)[2]),(-f,eye(r*da))),eye(db),db)
    z=Z(alpha,beta,Q(-f-g,2))
    raw=compose(kron(eye(r),z,da*db),compose(X,ig))
    assert compose(ig,raw)==raw
    return rank(z),rank(raw)

def sparse_columns(A,cols):
    v=[{} for _ in range(cols)]
    for (i,j),x in A.items():v[j][i]=x
    return v

def coordinates(P,sz):
    # A rational section and projection I,p of a spectral subspace.
    J=sparse_columns(P,sz)
    A={};p={}
    for i,v in enumerate(J):
        v=dict(v)
        while v:
            j=min(v)
            if j not in A:
                k=len(A);t=Q(v[j])
                A[j]=(k,scale(1/t,v))
                p[k,i]=t
                break
            k,M=A[j];t=v[j]
            p[k,i]=t
            v=add((1,v),(-t,M))
    I={(a,k):x for k,v in A.values() for a,x in v.items()}
    assert compose(I,p)==P and compose(p,I)==eye(len(A))
    return I,p,len(A)

def submodule(seed,ops):
    piv={};queue=list(seed)
    while queue:
        M=integral(queue.pop())
        while M:
            p=min(M)
            if p not in piv:
                M=integral(M);piv[p]=M
                queue.extend(bracket(A,M) for A in ops)
                break
            B=piv[p]
            M=add((B[p],M),(-M[p],B))
    return list(piv.values())

@lru_cache(None)
def reduced(mu,i):
    # i is a zero-based row in the middle block. The last occupation
    # equals mu[-1] on the minimal subspace. Both transverse tests are
    # imposed at this vector and then on its entire GL-orbit.
    m=len(mu)
    assert i<m-1
    f=mu[i]-i
    rho=mu[:i]+(mu[i]+1,)+mu[i+1:]
    E,wt,_=aux(mu);d=len(wt)
    I,p,a=coordinates(projector(mu,f),m*d)
    assert dim(rho)==a
    ops=[]
    for u in range(m):
        for v in range(m):
            if abs(u-v)>1:continue
            Z0=add((1,kron(matunit(u,v),eye(d),d)),(1,kron(eye(m),E[u,v],d)))
            Zr=compose(p,compose(Z0,I))
            if u==v==m-1:
                assert all(i==j for (i,j) in Zr)
                low=[j for j in range(a) if Zr.get((j,j),0)==mu[-1]]
            if u!=v:ops.append(Zr)
    assert len(low)==dim(rho[:-1])
    Im=defaultdict(dict);Pm=defaultdict(dict)
    for (u,v),x in I.items():
        if u//d==m-1:Im[u%d][v]=x
    for (u,v),x in p.items():
        if v//d==m-1:Pm[v%d][u]=x
    seed=[{(j,b):x for b,x in w.items()} for j in low for w in Im.values()]
    seed+=[{(b,j):x for b,x in w.items()} for j in low for w in Pm.values()]
    ann=submodule(seed,ops)
    assert all(sum(x for (j,k),x in A.items() if j==k)==0 for A in ann)
    return a*a-len(ann)

def one(n,r,shape,socle_limit=0):
    assert n>=2*r>0
    L=tuple(shape)+(0,)*(n-len(shape));m=n-2*r
    alpha=L[:r];beta=L[n-r:];mu=L[r:n-r]
    out=[];actual=Counter()
    # The one-box matches can be generated directly.
    xi=L[r:]
    for f,ix in addable(xi).items():
        for g,ib in addable(beta).items():
            if ix>=m and ix-m!=ib:continue
            t=Q(-f-g,2)
            gamma=beta[:ib]+(beta[ib]+1,)+beta[ib+1:]
            top,raw=fusion(alpha,beta,f,g)
            rho=mu if ix>=m else mu[:ix]+(mu[ix]+1,)+mu[ix+1:]
            bound=dim(rho)**2
            k=0
            if raw:
                assert raw==rank(Z(alpha,gamma,t))
                k=bound
                if ix<m-1 and ib==0 and mu[-1]==beta[0]:
                    k=reduced(mu,ix)
                actual[str(t)]+=k
            item=dict(v=str(t),i=ix+1,b=ib+1,rho=rho,gamma=gamma,
                      f=f,g=g,top_rank=top,fused_rank=raw,available=bound,dimension=k)
            if 0<dim(rho)<=socle_limit and rho:
                l=rank(exchange_image(rho,t))
                item['socle_rank']=l
                assert k==0 or k>=l
            out.append(item)
    return out,dict(actual)
if __name__=='__main__':
    import sys,json
    n,r,*lam=map(int,sys.argv[1:])
    print(json.dumps(one(n,r,lam,8),indent=2))

