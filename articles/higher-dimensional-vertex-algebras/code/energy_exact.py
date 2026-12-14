"""Rational energy-window tests and explicit coherent-vector enclosures.

All tensor operations are in the unnormalized polynomial Fock basis.
Intermediate states are NOT truncated. Floating display is never used to
test a sign. No external CAS is needed in this module.
"""
from fractions import Fraction as Q
from functools import cache
from math import prod, factorial, isqrt
from collections import Counter
from gram_exact import inertia


@cache
def partitions(n, lo=1):
    if n < 0:
        return ()
    if n == 0:
        return ((),)
    return tuple((j,)+p for j in range(lo,n+1) for p in partitions(n-j,j))


@cache
def gram(p):
    return prod(j**k*factorial(k) for j,k in Counter(p).items())


def current(m, p):
    if not m:
        return 0, ()
    if m < 0:
        return 1, tuple(sorted(p+(-m,)))
    count = p.count(m)
    if not count:
        return 0, ()
    v = list(p)
    v.remove(m)
    return m*count, tuple(v)


@cache
def L(m, p):
    """L_m = 1/2 sum_k :J_{m-k}J_k: . Support follows from positivity."""
    values = Counter()
    stop = sum(p)+abs(m)+1
    for k in range(-stop,stop+1):
        i, j = sorted((k,m-k))
        x, r = current(j,p)
        if x:
            y, s = current(i,r)
            if y:
                assert sum(s) == sum(p)-m
                assert sum(r) <= max(sum(p),sum(s))
                values[s] += Q(x*y,2)
    return dict(values)


def compose(i,j,p):
    v = Counter()
    for q,c in L(j,p).items():
        for r,x in L(i,q).items():
            v[r] += c*x
    return v


def commutator(m,n,p):
    v = compose(m,-n,p)
    v.subtract(compose(-n,m,p))
    rhs = Counter({q:(m+n)*a for q,a in L(m-n,p).items()})
    if m == n:
        rhs[p] += Q(m**3-m,12)
    assert v == rhs  # Counter ignores zero entries in Python >= 3.10
    return {q:a for q,a in v.items() if a}


def matnorm(M,d,twosided):
    """Least integer x with x*diag(d)-M >= 0 (and +M if two-sided)."""
    n = len(M)
    assert all(M[i][j]==M[j][i] for i in range(n) for j in range(i))
    if not n:
        return 0
    hi = max((sum(abs(z) for z in row)//d[i])+1 for i,row in enumerate(M))
    def cert(x):
        for sign in ([-1,1] if twosided else [-1]):
            a=[[Q(sign*M[i][j])+(d[i]*x if i==j else 0)
                for j in range(n)] for i in range(n)]
            if inertia(a)[1]:
                return False
        return True
    # Weighted Gershgorin gives a valid initial upper bound.
    lo = -1
    while hi-lo > 1:
        x=(lo+hi)//2
        if cert(x):
            hi=x
        else:
            lo=x
    assert cert(hi)
    assert hi==0 or not cert(hi-1)
    return int(hi)


def band_checks(N=8):
    total = 0
    for e in range(N+1):
        for p in partitions(e):
            assert L(0,p)==({p:e} if e else {})
            for m in range(1,N+1):
                for q,c in L(m,p).items():
                    assert gram(q)*c==gram(p)*L(-m,q)[p]
                for n in range(1,N+1):
                    commutator(m,n,p)
                    total += 1
    bands={}
    for L0 in (1,2,4,8):
        F=range(L0,2*L0)
        D,C=[],[]
        for e in range(N+1):
            ps=partitions(e)
            # The lowered column Gram is R^*R in the weighted input basis.
            A=[[sum(gram(y)*c*L(m,q).get(y,0) for m in F
                    for y,c in L(m,p).items()) for q in ps] for p in ps]
            d=matnorm(A,[gram(p) for p in ps],False)
            slots=[(m,p) for m in F for p in partitions(e-m)]
            B=[[gram(p)*commutator(m,n,q).get(p,0)
                for n,q in slots] for m,p in slots]
            c=matnorm(B,[gram(p) for m,p in slots],True)
            prev=max((D[e-n] for n in F if n<=e),default=0)
            assert d<=prev+c
            D.append(d); C.append(c)
        bands[str(L0)]={"column_squared_ceil":D,"commutator_ceil":C}
    # A naive cutoff before the commutator misses L_1 L_{-1}.
    v=(N,)
    lost=compose(1,-1,v)[v]
    assert lost > 0 and commutator(1,1,v)[v] == 2*N
    return {"max_energy":N, "all_exact_commutators":total,
            "bands":bands,"lost_diagonal_naive_cutoff":str(lost)}


def coherent_bounds(power, a):
    """Rigorous enclosure of the SQUARED normalized compression norm.

    N=2^a, M=N/a^2, epsilon=1/sqrt(a).  Use the decreasing integral
    comparison log(1+2M) <= L_M and L_N <= 2+log(2N).
    Here a is a square power of two, so M is an integer.  log 2 >= 2/3.
    No matrix diagonalization or floating harmonic sums are needed.
    """
    k = a.bit_length()-1
    assert a == 1<<k and isqrt(a)**2 == a and a > 2*k
    eps=Q(1,isqrt(a))
    loss=eps-Q(power,a*a)
    assert loss > 0
    min_L = Q(2,3)*(a-2*k+1)
    p_bad=(1-eps)/(a*a*min_L*loss**2)
    assert 0 <= p_bad < 1
    lower=((1-eps)*Q(a-2*k+1,a))**power*(1-p_bad)**2
    upper=(1+Q(4,a))**power
    assert 0 < lower < 1 < upper
    return {"p":power,"log2_cutoff":a,"lower_squared":str(lower),
            "upper_squared":str(upper),
            "lower_floor_ppm":(10**6*lower).__floor__(),
            "upper_ceil_ppm":(10**6*upper).__ceil__()}


def run():
    return {"virasoro":band_checks(),
            "coherent_squared_ratios":[coherent_bounds(p,a)
                 for p in (1,2,5) for a in (16,64,256,4096,65536)]}


if __name__ == "__main__":
    import json
    print(json.dumps(run(),indent=2))
