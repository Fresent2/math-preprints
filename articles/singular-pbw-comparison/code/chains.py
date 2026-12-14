"""Hilbert functions from interval decompositions and raw chain relations."""
from functools import lru_cache
from itertools import product,combinations_with_replacement
from math import comb
from exact import *
from pbw import symmetric_poly,conv,classical_residual

def tern(d):
    return comb(d+2,2) if d>=0 else 0

@lru_cache(None)
def incidence(degrees,edges):
    # Koszul formula for both directed pairings, tracked separately on rows and columns.
    total=0
    for cross in product(range(2),repeat=2*len(edges)):
        x=list(degrees);f=list(degrees)
        for i,(a,b) in enumerate(edges):
            f[a]-=cross[2*i]
            x[b]-=cross[2*i]
            f[b]-=cross[2*i+1]
            x[a]-=cross[2*i+1]
        h=(-1)**sum(cross)
        for d in x+f:h*=tern(d)
        total+=h
    return total

@lru_cache(None)
def run3(d):
    n=len(d)
    if n==0:return 1
    total=0
    for E in product((1,0),repeat=n-1):
        p=(0,)+E+(0,)
        if any(p[i]+p[i+1]>d[i] for i in range(n)):continue
        deg=[];edges=[];first=0
        for j in range(n):
            if p[j+1]:continue
            deg.append(sum(d[first:j+1])-(j-first))
            if j<n-1 and (first==j or d[j]>=2):
                edges.append((len(deg)-1,len(deg)))
            first=j+1
        total+=incidence(tuple(deg),tuple(edges))
    return total

@lru_cache(None)
def chain_dim(m,d):
    if not d:return 1
    if 0 in d:
        i=d.index(0)
        return chain_dim(m,d[:i])*chain_dim(m,d[i+1:])
    if m==1:return 1
    # First separate a fixed site with a scalar contribution.
    candidates=[i for i,x in enumerate(d) if x>=(1 if m==2 else 2)]
    pure=(lambda D:tern(sum(D))) if m==2 else run3
    return pure(d)+sum(pure(d[:i])*chain_dim(m,d[i+1:]) for i in candidates)

def site_weights(k,ell):
    if k==0:yield ()
    for a in range(k//ell+1):
        left=k-a*ell
        if left and left<ell+1:continue
        if not left and not a:continue
        for suffix in site_weights(left,ell+1):yield (a,)+suffix

def chain_hilbert(m,D,ell=1):
    return [sum(chain_dim(m,d) for d in site_weights(k,ell)) for k in range(D+1)]

def path_test(m,d):
    # No scalar decomposition or trace change of variables used to generate these rows.
    def y(a,i,j):return m*m*a+m*i+j
    I=range(m)
    def entry(a,b,i,j):return plus(*(mono(y(a,i,k),y(b,k,j)) for k in I))
    @lru_cache(None)
    def mons(a,t):return list(combinations_with_replacement(range(m*m*a,m*m*(a+1)),t))
    def multiples():
        for a in range(len(d)):
            for b in (a,a+1):
                if b==len(d):continue
                left=list(d);left[a]-=1;left[b]-=1
                if min(left)<0:continue
                multipliers=[tuple(j for e in tup for j in e)
                             for tup in product(*(mons(i,t) for i,t in enumerate(left)))]
                for i,j in product(I,repeat=2):
                    r=entry(a,b,i,j)
                    if a==b:
                        if i==j:axpy(r,entry(a,b,0,0),-1)
                    else:axpy(r,entry(b,a,i,j),-1)
                    if r:
                        for t in multipliers:yield prod(r,{t:1})
    n=1
    for t in d:n*=comb(t+m*m-1,t)
    rank=len(echelon(multiples()))
    predicted=chain_dim(m,tuple(d))
    check(n-rank==predicted,('raw versus filtered chain',m,d,n-rank,predicted))
    return dict(m=m,degrees=list(d),free=n,rank=rank,dimension=predicted)

def counterexample():
    # In the two-site dimension-four chain, X -> XT+TX is diagonal at this T.
    diags=[1,2]
    ops=[a+b for a,b in product(diags,repeat=2)]
    check(ops==[2,3,3,4])
    # In the series problem, the bottom off-diagonal block is c/(1-t*x);
    # test at c=1 and c=7 independently of the formal proof.
    tests=[]
    for c,t in product((1,7),diags):
        l=[1,t]+[0]*11
        r=[c*t**i for i in range(13)]
        for A,B in ((l,r),(r,l)):
            f=conv(A,[(-1)**i*y for i,y in enumerate(B)],12)
            check(f==[c]+12*[0])
        tests.append([c,t])
    return dict(T=diags,sylvester_diagonal=ops,square_difference=-3,open_forces_c0_zero=True,
                 series_examples_c_and_t=tests,series_through=12)

def get_chains(quick=False):
    D=14
    checks=[(2,(1,1,1)),(2,(1,2,1)),(3,(1,1,1))]
    if not quick:checks+=[(3,(1,1,1,1)),(3,(2,1,1)),(3,(1,2,1)),(3,(2,2)),(3,(1,1,2,1))]
    result=dict(obstruction=counterexample(),direct_paths=[path_test(m,d) for m,d in checks],hilbert=[])
    for m in [2,3]:
        n=m+2
        H=chain_hilbert(m,D)
        K=chain_hilbert(m,D,ell=2)
        F=symmetric_poly(n+m,D)
        full=conv(H,F,D)
        zero=[v-(full[i-2] if i>=2 else 0) for i,v in enumerate(full)]
        cut=conv(K,F,D)
        bound=4 if quick else (9 if m==2 else 6)
        for case,val in [('raw',full),('z2',zero),('K',cut)]:
            direct=classical_residual(n,1,bound,case)['full']
            check(direct==val[:bound+1],('classical versus path',case,direct,val))
        result['hilbert'].append(dict(n=n,p=1,m=m,through=D,raw=full,z2=zero,K=cut,
                 frame=F,residual=H,direct_weight_test_through=bound))
    return result

if __name__=='__main__':
    print(get_chains())

