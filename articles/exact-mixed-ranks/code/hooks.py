"""Pure combinatorics of the rank-one seed on (2,1,1), for N=m+2."""
from collections import Counter, defaultdict
from math import comb
from itertools import combinations_with_replacement as multi, permutations
from fractions import Fraction as Q
from functools import lru_cache


def partitions(n, cap=None):
    if n == 0:
        yield ()
        return
    for k in range(min(n,cap or n),0,-1):
        for tail in partitions(n-k,k):
            yield (k,)+tail


@lru_cache(None)
def weights(blocks, degree):
    """Character of a symmetric power of a direct sum of sl2 strings."""
    x = [b-1-2*i for b in blocks for i in range(b)]
    return Counter(sum(L) for L in multi(x,degree))


def heads(c):
    return c[0]+c[1]


def fixed_conic(d,p):
    if d < 0:
        return 0
    f = sum(i==j for i,j in enumerate(p))
    if f == 3:
        return 2*d+1
    if f == 1:
        return 1
    return (1,0,-1)[d%3]


@lru_cache(None)
def conic(lengths, labels):
    """Dimension of the cokernel of e2 on an unordered triple of nilpotent strings.
    lengths are nondecreasing. Equal labels indicate identical block indices."""
    a,b,c = lengths
    assert 0 < a <= b <= c
    G = [p for p in permutations(range(3)) if all(labels[p[i]]==labels[i] for i in range(3))]
    total = 0
    for d in range(a+b+c-2):
        if 2*d <= a+2*b-1:
            n = sum(fixed_conic(d,p)-sum(fixed_conic(d-lengths[i],p)
                       for i in range(3) if p[i]==i) for p in G)
            assert n % len(G) == 0 and n>=0
            total += n//len(G)
        else:
            v = max(0,2*(d-c)+1)
            if v >= a:
                continue
            assert c > b and len(G) <= 2
            total += a-v if len(G)==1 else (a+1)//2-max(0,d-c+1)
    return total


def nil_triples(blocks):
    B = sorted(blocks)
    out = 0
    for ids in multi(range(len(B)),3):
        labels = tuple(ids.index(i) for i in ids)
        out += conic(tuple(B[i] for i in ids),labels)
    return out


def basis_add(basis,row):
    """Rational row reduction of ternary count vectors only."""
    u = list(map(Q,row))
    for i,v in basis:
        if u[i]:
            u = [a-u[i]*b for a,b in zip(u,v)]
    j = next((i for i,x in enumerate(u) if x),None)
    if j is None:
        return basis
    r = tuple(t/u[j] for t in u)
    return tuple(sorted([(i,tuple(a-v[j]*b for a,b in zip(v,r))) for i,v in basis]+[(j,r)]))


@lru_cache(None)
def triples(c):
    return tuple(tuple(t.count(i) for i in range(c)) for t in multi(range(c),3)
                 if len(set(t))>=2)


@lru_cache(None)
def flats(c):
    """All rationally closed triple patterns avoiding the coordinate vectors.
    Breadth first search of row spaces, cached and deduplicated."""
    H = triples(c)
    units = [tuple(int(i==j) for j in range(c)) for i in range(c)]
    stack = [()]
    visited = {()}
    out = []
    while stack:
        q = stack.pop()
        mask = []
        for j,v in enumerate(H):
            z = basis_add(q,v)
            if z == q:
                mask.append(j)
            elif z not in visited:
                visited.add(z)
                if all(basis_add(z,u) != z for u in units):
                    stack.append(z)
        out.append(tuple(mask))
    return tuple(sorted(out))


def zero_sum_count(blocks,vec):
    char = {0:1}
    for a,k in zip(blocks,vec):
        if not k:
            continue
        d = Counter()
        for j,n in weights((a,),k).items():
            for i,v in char.items():
                d[i+j] += n*v
        char = d
    return heads(Counter(char))


@lru_cache(None)
def nonzero_kappas(blocks):
    c = len(blocks)
    nums = tuple(zero_sum_count(blocks,v) for v in triples(c))
    return tuple(sorted({sum(nums[j] for j in flat) for flat in flats(c)}))


def strata(m):
    assert m >= 2
    q = comb(m,2)
    for zero_dim in range(m+1):
        h = m-zero_dim
        for zb in partitions(zero_dim):
            l = m-len(zb)
            b = q-comb(m-l,2)
            nb = tuple(t-1 for t in zb if t>1)
            base = nil_triples(nb)+h*heads(weights(nb,2))
            for non in partitions(h):
                for extra in nonzero_kappas(non):
                    kappa = base+extra
                    central = l+comb(m+1,2)*l-comb(l+2,3)-kappa
                    low,high = central+2*b,central+b+q
                    assert 0 <= low <= high
                    yield dict(zero=zb,nonzero=non,l=l,kappa=kappa,b=b,M=central,
                               triple=(central+b,central,central+b),interval=(low,high))


def formula(m):
    rows = list(strata(m))
    A = sorted({x for z in rows for x in range(z['interval'][0],z['interval'][1]+1)})
    B = list(range(comb(m,2)+1))
    return {'m':m,'N':m+2,'-1/2':A,'1':B+[2*comb(m,2)+m+comb(m,3)],
            'ordinary':B,'triple':sorted({v['triple'] for v in rows}),
            'flat_counts':[len(flats(i)) for i in range(m+1)]}

