"""Two successive Pieri matches for the transfer theorem.
A label records the unprojected middle space. The displayed dimension is
an upper bound unless the descent tests pass (automatic in the gap range).
No ambient representation is constructed here.
"""
from fractions import Fraction as Q
from collections import Counter,defaultdict
from duality import dim

def branch(lo,hi):
    if not lo:
        yield ()
        return
    for a in range(lo[0],hi[0]+1):
        for b in branch(lo[1:],tuple(min(x,a) for x in hi[1:])):
            yield (a,)+b

def strip(a,b):
    return tuple(j-i for i,(l,h) in enumerate(zip(a,b)) for j in range(l,h))

def addable(x):
    return {a-i:i for i,a in enumerate(x) if i==0 or a<x[i-1]}

def reverse_path(x,word,pair_sum):
    for c in word[::-1]:
        i=addable(x).get(pair_sum-c)
        if i is None:return None
        x=x[:i]+(x[i]+1,)+x[i+1:]
    return x

def below(x,y):
    return len(x)==len(y) and all(a<=b for a,b in zip(x,y))

def channels(n,r,shape,raw=False):
    assert r>0 and 2*r<=n and len(shape)<=n
    lam=tuple(shape)+(0,)*(n-len(shape))
    assert lam[-1]>=0 and all(x>=y for x,y in zip(lam,lam[1:]))
    m=n-2*r
    a,mu,b=lam[:r],lam[r:n-r],lam[n-r:]
    eta=lam[r:];tau=lam[:n-r]
    h=sum(a)-sum(b)
    gap=min(lam[r-1]-lam[r],lam[n-r-1]-lam[n-r])
    for nu in branch(eta,tau):
        path=strip(eta,nu);d=len(path)
        if d==0:continue
        rho,om=nu[:m],nu[m:]
        for initial in addable(b):
            u=path[-1]+initial
            gam=reverse_path(b,path,u)
            if gam is None or not below(om,gam):continue
            path2=strip(om,gam);e=len(path2)
            kap=reverse_path(mu,path2,u)
            if kap is None: continue
            assert sum(rho)==sum(kap) and e<=d
            conditions=(below(gam,a),below(gam,nu[:r]),below(kap,tau[:m]))
            if not raw and not all(conditions):continue
            if d<=gap:
                assert rho==kap and all(conditions),(lam,r,nu,gam,kap)
            yield dict(d=d,e=e,j=h-d,v=str(-Q(u,2)),nu=nu,gamma=gam,rho=rho,omega=om,
                       kappa=kap,dim_bound=dim(rho)*dim(kap),stable=d<=gap,
                       branch_possible=all(conditions),input_contents=path,second_input_contents=path2)

def test(z):
    n,r,lam=z['N'],z['r'],z['shape']
    actual=Counter({(t,int(j)):v for t,b in z['roots'].items() for j,v in b.items()})
    upper=Counter()
    labels=list(channels(n,r,lam))
    for a in labels:upper[a['v'],a['j']]+=a['dim_bound']
    assert not actual-upper,(n,r,lam,actual-upper)
    for a in labels:
        if a['stable']:
            k=(a['v'],a['j'])
            assert actual[k]==upper[k],(n,r,lam,k)
    return labels,upper,actual

if __name__=='__main__':
    import sys,json
    n,r,*lam=map(int,sys.argv[1:])
    print(json.dumps(list(channels(n,r,lam)),indent=2))

