"""Independent full and zero-torus-weight tests for matrix series.
No cutoff on the number of generators in the actual algebra is imposed.
All equations and multipliers in the specified homogeneous part are included.
"""
from functools import cache
from itertools import combinations, permutations, product
from collections import Counter
from math import comb
from exact import check, echelon, addto, axpy, digest

def polyprod(a,b,t):
    y=[0]*(t+1)
    for i,n in enumerate(a[:t+1]):
        for j,m in enumerate(b[:t+1-i]):
            y[i+j]+=n*m
    return tuple(y)

@cache
def gauss(n,k):
    if k==0 or k==n:return (1,)
    a=list(gauss(n-1,k-1))
    b=[0]*k+list(gauss(n-1,k))
    for i,v in enumerate(a):b[i]+=v
    return tuple(b)

@cache
def whittaker(lam,t,zero):
    """Branching for q-Whittaker polynomials, all variables 1 or one weight.
    In the weight test we retain equal exponents (trivial on SL).
    """
    if len(lam)==1:return (1,)
    d=sum(lam);m=len(lam)
    if zero and d%m:return (0,)
    y=[0]*(t+1)
    for mu in product(*(range(b,a+1) for a,b in zip(lam,lam[1:]))):
        if zero and sum(mu)*m!=d*(m-1):continue
        h=whittaker(mu,t,zero)
        for a,b,c in zip(lam,lam[1:],mu):
            h=polyprod(h,gauss(a-b,a-c),t)
        for i,z in enumerate(h):y[i]+=z
    return tuple(y)

def cols(d,m):
    if not d:yield ();return
    for i in range(min(d,m),0,-1):
        for p in cols(d-i,i):yield (i,)+p

def current(m,l,d,zero=False,reduced=False):
    t=d-l
    N=0
    for p in cols(l,m//2 if reduced else m):
        shift=sum(max(0,a+b-m) for a in p for b in p)
        if shift>t:continue
        wt=tuple(sum(a>i for a in p)+sum(m-a>i for a in p) for i in range(m))
        h=list(whittaker(wt,t-shift,zero))
        h+=[0]*(t-shift+1-len(h))
        for n in Counter(p).values():
            for s in range(1,n+1):
                for i in range(s,t-shift+1): h[i]+=h[i-s]
        N+=h[t-shift]
    return N

def difference(x,y):return tuple(a-b for a,b in zip(x,y))
def root(m,i,j):return tuple(int(i==k)-int(j==k) for k in range(m))
def words(m,l,d,target=None,first=0,prefix=(),odd=False):
    if not l:
        if not d and not any(target or ()):yield prefix
        return
    if l*(first//(m*m)+1)>d:return
    if target is not None and sum(abs(c) for c in target)>2*l:return
    for k in range(first,m*m*(d//l)):
        degree=k//(m*m)+1
        if odd and not degree%2:continue
        small=None if target is None else difference(target,root(m,(k//m)%m,k%m))
        yield from words(m,l-1,d-degree,small,k,prefix+(k,),odd)

def parts(q,k):
    if k==1:yield (q,);return
    for i in range(1,q-k+2):
        for p in parts(q-i,k-1):yield (i,)+p

def equations(m,N):
    """Kinds are nested for Z, Z/(eta), Z/(eta,theta), and the reduced ring."""
    rg=range(m)
    def idx(t,i,j):return (t-1)*m*m+i*m+j
    for d in range(2,N+1):
        eta={}
        for i,j in product(rg,repeat=2):
            z={}
            for a in range(1,d):
                for b in rg:
                    u=tuple(sorted((idx(a,i,b),idx(d-a,b,j))))
                    sign=(-1)**(d-a-1)
                    addto(z,u,sign)
                    if i==j:addto(eta,u,(a-1)*sign)
            if z:yield 0,d,2,root(m,i,j),z
        if d%2 and eta:yield 1,d,2,(0,)*m,eta
    yield 2,1,1,(0,)*m,{(idx(1,i,i),):1 for i in rg}
    k=m//2+1
    for d in range(k,N+1):
        for A,B in product(combinations(rg,k),repeat=2):
            z={}
            for p in permutations(B):
                s=(-1)**sum(x>y for i,x in enumerate(p) for y in p[i+1:])
                for t in parts(d,k):
                    addto(z,tuple(sorted(idx(h,i,j) for h,i,j in zip(t,A,p))),s)
            wt=tuple(int(i in A)-int(i in B) for i in rg)
            yield 3,d,k,wt,z

def component(m,l,d,eqs,zero=False):
    target=(0,)*m if zero else None
    free=sum(1 for w in words(m,l,d,target))
    bykind=[[] for _ in range(4)]
    for kind,deg,ln,w,p in eqs:
        if deg>d or ln>l or d-deg<l-ln:continue
        tar=None if target is None else difference(target,w)
        for u in words(m,l-ln,d-deg,tar):bykind[kind].append({tuple(sorted(v+u)):a for v,a in p.items()})
    rows=[u for b in bykind for u in b]
    piv=[]
    echelon(rows,track=piv)
    sizes=[len(b) for b in bykind]
    vals=[free-sum(i<sum(sizes[:j+1]) for i,_,_ in piv) for j in range(4)]
    a=current(m,l,d,zero)
    b=current(m,l,d,zero,True)
    check(vals[2:]==[a,b],('series',m,l,d,zero,vals,a,b))
    marked=tagged_character(m,l,d-l,zero)[-1] if l<=m+1 else None
    if marked is not None:check(vals[0]==marked,('marked',m,l,d,zero,vals[0],marked))
    return {'length':l,'free':free,'rows_added':sizes,'dims':vals,'marked':marked,
            'current':[a,b],'minor_sha256':digest(piv)}

def series(m,D,zero=False):
    eqs=list(equations(m,D))
    vals=[]
    for d in range(1,D+1):
        rows=[component(m,l,d,eqs,zero) for l in range(1,d+1)]
        free=sum(1 for l in range(1,d+1) for v in words(m,l,d,(0,)*m if zero else None,odd=True))
        z=sum(r['dims'][0] for r in rows)
        check(z==free, ('odd modes',m,d,zero,z,free))
        vals.append({'degree':d,'Z':z,'odd_matrices':free,'components':rows})
    return {'m':m,'zero_torus_weight':zero,'through':D,'components':vals}

def certificate(quick=False):
    tests=[(1,6,False),(2,4,False),(3,4,True)] if quick else [
        (1,10,False),(2,7,False),(3,5,False),(3,6,True),(4,5,True),(5,4,True)]
    return {'field':'Q','dimensions':['Z','Z/(eta)','Z/(theta,eta)','Z/(theta,eta,large minors)'],
            'series':[series(*args) for args in tests]}

def tagged_character(m,d,N,zero=False):
    """d counts slots, q counts sum of indices. Only d <= m+1 is asserted."""
    check(0<=d<=m+1,'length out of range')
    y=[0]*(N+1)
    def wt(p):
        return tuple(sum(x>i for x in p)-sum(m-x<=i for x in p)+len(p) for i in range(m))
    def norm2(mu):
        return sum(x*x for x in mu)-(sum(mu)**2//m)
    for r in range(d//2+1):
        for l in range(min(m,d-2*r)+1):
            for p in cols(d-l-2*r,m):
                shift=r+sum(max(0,a+b-m) for a in p for b in p)+sum(max(0,2*a+l-m)-max(0,2*a-m) for a in p)
                if shift>N:continue
                mu=wt(p)
                q=[0]*shift+list(whittaker(mu,N-shift,zero))
                q+=[0]*(N+1-len(q))
                k=p[0] if p else 0
                a=min(k,m-k)
                T=min(a,max(0,2*k+l-m)-max(0,2*k-m))
                c=p.count(k)
                for i in range(1,T+1):
                    nu=wt((a-i,)+p[1:])
                    j=(norm2(mu)-norm2(nu))//2
                    start=shift+j-c*i
                    if start>N:continue
                    w=whittaker(nu,N-start,zero)
                    for t,b in enumerate(w):
                        if t+start<=N:q[t+start]+=b
                        if t+start+c<=N:q[t+start+c]-=b
                for j in range(1,r+1):
                    for i in range(2*j,N+1):q[i]+=q[i-2*j]
                for cnt in Counter(p).values():
                    for j in range(1,cnt+1):
                        for i in range(j,N+1):q[i]+=q[i-j]
                for i,v in enumerate(q):y[i]+=v
    return y


if __name__=='__main__':
    from time import monotonic
    import sys
    st=monotonic()
    for m,D,z in [(1,10,False),(2,7,False),(3,5,False),(3,6,True),(4,5,True),(5,4,True)]:
        for r in series(m,D,z)['components']:
            print(m,z,r['degree'],r['Z'],[sum(v['dims'][i] for v in r['components']) for i in range(4)],round(monotonic()-st,2),flush=True)


