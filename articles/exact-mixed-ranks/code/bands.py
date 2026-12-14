"""Closed intervals and a two-sided arithmetic certificate for the short range."""
from math import comb as C
from hooks import partitions, nil_triples, heads, weights


def T(i):
    return C(i+1,2)


def U(m,l):
    return l*(1+T(m))-C(l+2,3)+2*C(m,2)-C(m-l,2)


def B(m,l):
    return U(m,l)-C(m-l,2)-C(l+2,3)


def bands(m):
    assert m >= 2
    s = m//2
    gaps = {3:[12,13],5:[46,47,48,51],7:[114,115],8:[182]}
    return [(B(m,i),U(m,i)) for i in range(s)]+[(B(m,s),U(m,m))],gaps.get(m,[])


def expand(b):
    ranges, gaps = b
    return {u for a,z in ranges for u in range(a,z+1)}-set(gaps)


def coalesce(S):
    rows = []
    for x in sorted(S):
        if rows and rows[-1][1]+1==x:
            rows[-1][1] = x
        else:
            rows.append([x,x])
    return rows


def bounds(h):
    """Upper by a sign order. Lower by two independent reciprocal pairs."""
    upper = max(T(a)*(h-a) for a in range(h+1))
    lower = {T(a)*b+c for a in range(h+1) for b in range(h-a+1)
             for c in range(max(1,h-a-b))}
    assert min(lower) == 0 and max(lower) == upper
    return lower,upper


def short(m, nil_func=nil_triples):
    assert 2 <= m <= 10
    lower, upper, audit = set(),set(),[]
    for total in range(m+1):
        h = m-total
        low,hi = bounds(h)
        for blocks in partitions(total):
            l = m-len(blocks)
            nil = tuple(k-1 for k in blocks if k>1)
            zeros = nil_func(nil)
            pair = heads(weights(nil,2))
            base = zeros+h*pair
            end = U(m,l)-base
            w = C(m-l,2)
            upper.update(range(end-w-hi,end+1))
            for c in low:
                lower.update(range(end-w-c,end-c+1))
            audit.append([blocks,h,l,zeros,pair,end,w,hi])
    exact = expand(bands(m))
    assert lower == upper == exact, (lower^upper,upper^exact)
    ranges,gaps = bands(m)
    assert all(g in expand((ranges,[])) for g in gaps)
    return dict(m=m,points=len(exact),ranges=coalesce(exact),gaps=gaps,
                counts=[len(lower),len(upper)],data=audit)


def check_large(m):
    """Test displayed arithmetic inequalities, using no orbit computations."""
    assert m >= 11
    s = m//2
    assert B(m,m)==B(m,s)-2*C(s+2,3)
    for l in range(1,m+1):
        n = m-l
        w = C(n,2)
        assert U(m,l)-U(m,l-1) == 1+w+n*(l+2)
        if l <= s:
            assert (l+1)**2//4 <= w+1
            continue
        if n <= 2:
            if not n:
                continue
            if n == 1:
                assert l >= 4
            else:
                h = l-1
                assert h >= 8 and 3*(h-3)+2 >= 2*h and 3*l-2>=2*(l+2)
            continue
        goal = n*(l+2)
        A = 0
        for v in range(n+1):
            h = l-v
            assert A==C(v+2,3)+h*T(v)
            if A >= goal:
                break
            assert v < n and v*(v+1) < 6*n
            a = 1
            while T(a) < v+1:
                a += 1
            assert T(a) <= w
            reach = max(h-1,T(a)*(h-a))
            if A+reach >= goal:
                break
            assert reach+w+1 >= (v+1)*h, (m,l,n,v,a)
            A += (v+1)*h
        else:
            raise AssertionError((m,l))
    return True

