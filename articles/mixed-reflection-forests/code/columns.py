"""Closed formula, including rank one, one column, and determinant twists.
Coordinates in a record: v=(s-2*twist)/2; j=2a+b; GL(Q) types run
from 0 to p, once each. Overlapping records must be ADDED.
"""
from fractions import Fraction
from math import comb,prod
from collections import Counter,defaultdict

def records(N,r,H,K,twist=0):
    assert 0<=K<=H<N and 0<=2*r<=N and twist>=0
    m=N-2*r
    h=min(H,r,N-H)+min(K,r,N-K)
    g=min(K,N-H)
    out=[]
    def emit(a,b,s,p,branch):
        j=2*a+b
        if j>=h:return
        assert 0<=p<=m//2
        out.append(dict(a=a,b=b,p=p,branch=branch,j=j,v=str(Fraction(s,2)-twist),
                        delta=comb(m,p)**2))
    for a in range(min(g,r)):
        n,R,X,Y=N-2*a,r-a,H-a,K-a
        for s,d,symbol in ((X-1,Y,'I'),(Y-2,X-Y,'II')):
            L=min(d,n-d)
            b=min(R,L)
            emit(a,b,s,L-b,symbol)
    if g<r:
        s=H-g-1 if K==g else K-g-3
        for b in range(h-2*g):
            emit(g,b,s-b,0,'III')
    z=max(0,min(g,r-max(K,N-H)))
    assert len(out)==h-z
    return h,z,out

def closed(N,r,shape):
    assert 0<=2*r<=N and len(shape)<=N
    ll=tuple(shape)+(0,)*(N-len(shape))
    assert tuple(sorted(ll,reverse=True))==ll and ll[-1]>=0
    twist=ll[-1]
    x=tuple(d-twist for d in ll)
    assert x[0]<=2
    H,K=[sum(a>=b for a in x) for b in (1,2)]
    h,z,rows=records(N,r,H,K,twist)
    m=N-2*r
    mu=x[r:N-r]
    q=int(prod(Fraction(mu[i]-mu[j]+j-i,j-i) for j in range(m) for i in range(j)))
    jumps=defaultdict(Counter)
    for row in rows:jumps[row['v']][row['j']]+=row['delta']
    return dict(h=h,z=z,q=q,twist=twist,H=H,K=K,records=rows,
                roots=dict(jumps),generic_dimension=q*q)

def multiplets(row,m):
    return [((1,)*p+(0,)*(m-2*p)+(-1,)*p,comb(m,p)**2-(comb(m,p-1)**2 if p else 0))
            for p in range(row['p']+1)]

def check(N,r,shape,actual):
    f=closed(N,r,shape)
    assert f['generic_dimension']==actual['generic_dimension']
    assert f['roots']=={t:{int(j):v for j,v in D.items()} for t,D in actual['roots'].items()}
    if 'sectors' in actual:
        real=Counter()
        for s in actual['sectors']:
            for t,k in s['roots'].items():real[t,s['j'],tuple(s['eta'])]+=k
        pred=Counter()
        for row in f['records']:
            for wt,d in multiplets(row,N-2*r):
                pred[row['v'],row['j'],wt]+=1
        assert pred==real,(N,r,shape,real,pred)
    return f

if __name__=='__main__':
    import sys,json
    n,r,*lam=map(int,sys.argv[1:])
    print(json.dumps(closed(n,r,lam),indent=2))

