"""Exact 5/6-point cycle correlators and rectangular energy cutoffs.

The geometry is collinear. No conformal-block fit or quadrature is used.
The field at vertex i is B_{i,i+1} (indices cyclic). Each flavour occurs
twice, so Wick contraction gives one cycle. N=3 is a genuine free model.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, prod
from itertools import product

COLOURS=3


def coeff(k,p):
    return comb(k+p-1,p-1)


def exact_cycle(x,p):
    return F(COLOURS,1)/prod(abs(x[i]-x[i-1])**p for i in range(len(x)))


def poly(q,p,k):
    # Closed form saves work at the large cutoffs. The small-case brute
    # force enumeration below uses unresummed binomial coefficients.
    return (1-negative_binomial_tail(q,p,k))/(1-q)**p


@lru_cache(None)
def negative_binomial_tail(q,p,k):
    if k<0: return F(1)
    assert p in (1,2)
    return q**(k+1)*(1 if p==1 else (k+2)-(k+1)*q)


@lru_cache(None)
def two_edge_tail(a,b,p,k):
    # P(X+Y>k) for normalized absolute weights on the two crossing edges.
    val=negative_binomial_tail(a,p,k)
    val+=(1-a)**p*sum(coeff(j,p)*a**j*negative_binomial_tail(b,p,k-j)
                       for j in range(k+1))
    return val


def comb_cut(x,p,levels,reverse=False):
    """Physical correlator with the radial scalar factors restored."""
    r=tuple(abs(y) for y in x)
    assert all(r[i]>r[i+1] for i in range(len(r)-1))
    q=tuple(x[i+1]/x[i] for i in range(len(x)-1))
    qabs=tuple(map(abs,q))
    Q=prod(q)
    b=tuple(l-p for l in levels)
    assert len(b)==len(q)
    values=range(min(b)+1)
    if reverse: values=reversed(values)
    # The edge (last,first) crosses EVERY cut. Adjacent edges are local.
    factor=F(COLOURS,1)*prod(qabs)**p/prod(t**p for t in r)
    partial=factor*sum((coeff(k,p)*Q**k*prod(poly(t,p,cap-k) for t,cap in zip(q,b))
                        for k in values),F(0))
    t=tuple((1+s)/2 for s in qabs)
    majorant=F(COLOURS,1)*prod(t)**p/(prod(y**p for y in r)*
                 (1-prod(t))**p*prod((1-s)**p for s in t))
    bound=majorant*sum((a/b)**(l+1) for a,b,l in zip(qabs,t,levels))
    independent=factor/((1-Q)**p*prod((1-t)**p for t in q))
    assert independent==exact_cycle(x,p)
    assert abs(partial-independent)<=bound
    absolute=factor/((1-abs(Q))**p*prod((1-t)**p for t in qabs))
    union=absolute*sum(two_edge_tail(abs(Q),t,p,cap) for t,cap in zip(qabs,b))
    assert abs(partial-independent)<=union
    return partial,min(bound,union)


def comb_bruteforce(x,p,levels):
    """Independent enumeration of edge occupancies for the small cases."""
    radii=tuple(map(abs,x))
    base=prod(F(1,y**p) for y in radii)
    signs=[1 if y>0 else -1 for y in x]
    n=len(x)
    edges=[(i,i+1) for i in range(n-1)]+[(0,n-1)]
    result=F(0)
    for modes in product(range(max(levels)-p+1),repeat=n):
        twice=[0]*(n-1)
        weight=F(COLOURS)*base
        for (i,j),mode in zip(edges,modes):
            for k in range(i,j):
                twice[k]+=p+2*mode
            weight*=coeff(mode,p)*(signs[i]*signs[j])**mode
        if any(a>2*b for a,b in zip(twice,levels)): continue
        assert all(x%2==0 for x in twice)
        result+=weight*prod((radii[i+1]/radii[i])**(twice[i]//2) for i in range(n-1))
    return result


def pair_geometry():
    # Order from largest to smallest coordinate. For each pair the first
    # vertex lies to the right of its centre. The closing edge has plus sign.
    c=(F(16),F(9),F(3))
    r=(F(1),F(2,3),F(1,2))
    points=tuple(a+s*b for a,b in zip(c,r) for s in (1,-1))
    return c,r,points


def snow_exact(c,r,p,absolute=False):
    f=F(COLOURS)/prod((2*a)**p for a in r)
    for i,j in ((0,1),(1,2),(0,2)):
        sign=-1 if absolute or (i,j)!=(0,2) else 1
        f/= (c[i]-c[j]+sign*(r[i]+r[j]))**p
    return f


@lru_cache(None)
def snow_table(p,maximum,reverse=False):
    c,r,_=pair_geometry()
    caps=maximum-p
    terms={(0,0,0):F(COLOURS)/prod((2*s)**p for s in r)}
    edges=[(0,1),(1,2),(0,2)]
    if reverse: edges.reverse()
    for i,j in edges:
        gap=c[i]-c[j]
        sign=-1 if (i,j)==(0,2) else 1
        weights={(l,m):F(coeff(l+m,p)*comb(l+m,l),gap**p)
                 *(sign*r[i]/gap)**l*(sign*r[j]/gap)**m
                 for l in range(caps+1) for m in range(caps+1)}
        nxt={}
        for key,value in terms.items():
            for l in range(caps-key[i]+1):
                for m in range(caps-key[j]+1):
                    z=list(key)
                    z[i]+=l
                    z[j]+=m
                    t=tuple(z)
                    nxt[t]=nxt.get(t,F(0))+value*weights[l,m]
        terms=nxt
    return terms


def snow_cut(p,levels,table):
    c,r,x=pair_geometry()
    total=exact_cycle(x,p)
    assert total==snow_exact(c,r,p)
    # Each pair carries lowest energy d-2 = p. Normalize the external
    # scaling by (radius)^2p per pair to compare the enlarged geometry.
    ratio=F(5,2)
    big=tuple(a*ratio for a in r)
    assert all(c[i]-c[j]>big[i]+big[j] for i,j in ((0,1),(1,2),(0,2)))
    majorant=ratio**(6*p)*snow_exact(c,big,p,True)
    bound=majorant*sum(ratio**(-l-1) for l in levels)
    partial=sum((v for t,v in table.items() if all(p+i<=j for i,j in zip(t,levels))),F(0))
    assert abs(partial-total)<=bound
    union=F(0)
    for i in range(3):
        a,b=[r[i]/(abs(c[i]-c[j])-r[j]) for j in range(3) if i!=j]
        union+=two_edge_tail(a,b,p,levels[i]-p)
    union*=snow_exact(c,r,p,True)
    assert abs(partial-total)<=union
    return partial,min(bound,union)


def log_row(d,n,kind,path,limits,partial,exact,bound):
    err=abs(partial-exact)
    return dict(d=d,n=n,channel=kind,path=path,cutoffs=" ".join(map(str,limits)),
                exact=str(exact),partial=str(partial),error=str(err),bound=str(bound),
                relative=f"{float(err/exact):.12g}",relative_bound=f"{float(bound/exact):.12g}")


def run(maximum=12):
    rows=[]
    assert maximum>=8
    for d in (3,4):
        p=d-2
        for n in (5,6):
            x=tuple(F(2)**(n-i) for i in range(n)) if n==5 else pair_geometry()[2]
            small=(p+2,)*(n-1)
            assert comb_cut(x,p,small)[0]==comb_bruteforce(x,p,small)
            alternating=tuple((-1)**i*t for i,t in enumerate(x))
            assert comb_cut(alternating,p,small)[0]==comb_bruteforce(alternating,p,small)
            exact=exact_cycle(x,p)
            for e in (4,6,8,10,12,16,24,32,64,128,256):
                for name,ls in (("equal",[e]*(n-1)),("increasing",[e+2*i for i in range(n-1)]),
                                ("decreasing",[e+2*i for i in reversed(range(n-1))])):
                    a,b=comb_cut(x,p,ls)
                    assert comb_cut(x,p,ls,reverse=True)[0]==a
                    rows.append(log_row(d,n,"comb",name,ls,a,exact,b))
        tab=snow_table(p,maximum)
        assert snow_table(p,maximum,True)==tab
        c,r,x=pair_geometry()
        exact=exact_cycle(x,p)
        for e in range(4,maximum+1,2):
            for name,ls in (("equal",[e]*3),("increasing",[e-2,e-1,e]),
                            ("decreasing",[e,e-1,e-2])):
                a,b=snow_cut(p,ls,tab)
                rows.append(log_row(d,6,"three_pairs",name,ls,a,exact,b))
    return rows


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

