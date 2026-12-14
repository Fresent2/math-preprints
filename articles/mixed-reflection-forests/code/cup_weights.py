"""A two-column parabolic character calculation over the integers.
Given the shifted lists X and Y (length m), discard their intersection
when making cups. Keep it in BOTH Weyl products. A compatible cup has
one endpoint in each list. The values of the cup weights are obtained
by unitriangular inversion, with no spectrum or matrix computation.
"""
from functools import lru_cache
from math import prod

def weyl(x):
    # Increasing or decreasing shifted coordinates may be passed here.
    a=sorted(x,reverse=True)
    assert len(a)==len(set(a))
    b=prod(a[i]-a[j] for j in range(len(a)) for i in range(j))
    c=prod(j-i for j in range(len(a)) for i in range(j))
    d,r=divmod(b,c)
    assert not r
    return d

def dimension(shape):
    return weyl([x-i for i,x in enumerate(shape)])

def compatible(vertices,first):
    if not vertices:
        yield ()
        return
    start=vertices[0]
    diff=1 if start in first else -1
    for i in range(1,len(vertices)):
        end=vertices[i]
        diff+=1 if end in first else -1
        if diff or (end in first)==(start in first):continue
        for left in compatible(vertices[1:i],first):
            for right in compatible(vertices[i+1:],first):
                yield ((start,end),)+left+right

def parabolic(X,Y,forbidden=(),full=False):
    assert len(X)==len(Y) and len(set(X))==len(X) and len(set(Y))==len(Y)
    A=set(X);B=set(Y)
    C=A&B
    V=tuple(sorted(A^B))
    F=set(forbidden)
    assert all(b in A-B and a in B-A and V.index(a)+1==V.index(b) for a,b in F)
    weights={}
    def coefficient(M):
        if M not in weights:
            U={a for a,b in M}
            W={b for a,b in M}
            d=weyl(U|C)*weyl(W|C)
            # Every different compatible diagram has a strictly smaller sum
            # of left endpoints than M. The recursion is acyclic.
            for L in compatible(V,U):
                if L!=M:
                    assert sum(x for x,y in L)<sum(U)
                    d-=coefficient(L)
            assert d>=0
            weights[M]=d
        return weights[M]
    total=0;keep=0;terms=[]
    for L in compatible(V,A):
        included=F.isdisjoint(L)
        if not included and not full:continue
        a=coefficient(L)
        if included:keep+=a
        if full:
            total+=a
            terms.append(dict(arcs=L,weight=a,kept=included))
    if full:
        assert total==weyl(X)*weyl(Y)
        return dict(X=X,Y=Y,doubled=sorted(C),forbidden=sorted(F),terms=terms,
                    dimension=keep,raw=total,diagrams_evaluated=len(weights))
    return keep

def dimension_cut(rho,i,l,full=False):
    # i is a zero-based row, l is the strip length.
    m=len(rho)
    assert i<m-1 and 1<=l<=rho[i]-rho[i+1]
    u=rho[i]-i+rho[-1]-l
    X=tuple(z-j for j,z in enumerate(rho))
    Y=tuple(u-z-j for j,z in enumerate(reversed(rho)))
    F=((Y[0],X[i]),(Y[m-1-i],X[-1]))
    assert all(b-a==l for a,b in F)
    ans=parabolic(X,Y,F,full)
    assert 0<(ans['dimension'] if full else ans)<=dimension(rho)**2
    return ans

@lru_cache(None)
def transverse_dimension(rho,i,l):
    return dimension_cut(rho,i,l,False)

if __name__=='__main__':
    import sys,json
    i,l,*rho=map(int,sys.argv[1:])
    print(json.dumps(dimension_cut(tuple(rho),i-1,l,True),indent=2))

