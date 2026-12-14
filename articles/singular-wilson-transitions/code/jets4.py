"""Exact Chevalley-Eilenberg check. Positive jets only, all charge-zero
two-chains, with no invariant-tensor ansatz. No truncation below the
weight under test. Rows are integer, elimination uses rational numbers."""

from itertools import combinations, product
from functools import cache
from collections import defaultdict
from fractions import Fraction
from math import comb


def rank(rows):
    piv = {}
    for row in rows:
        x = {i: Fraction(a) for i, a in row.items() if a}
        while x:
            p = min(x)
            z = x.pop(p)
            if p not in piv:
                piv[p] = {i: a / z for i, a in x.items()}
                break
            for i, b in piv[p].items():
                y = x.get(i, 0) - z * b
                if y:
                    x[i] = y
                else:
                    x.pop(i, None)
    return len(piv)


@cache
def bracket(m, x, y):
    # x=(spectral degree,row,column). For even degree the matrix unit
    # in the upper block has trace-compensating bottom diagonal.
    d, i, j = x
    f, p, q = y
    u = [(i, j, 1)]
    v = [(p, q, 1)]
    if i == j:
        u.append((m, m, -1))
    if p == q:
        v.append((m, m, -1))
    out = defaultdict(int)
    for a, b, s in u:
        for r, h, t in v:
            if b == r:
                out[d + f, a, h] += s * t
            if h == a:
                out[d + f, r, b] -= s * t
    assert sum(out[d + f, i, i] for i in range(m + 1)) == 0
    return {k: v for k, v in out.items() if v and k[1:] != (m, m)}


def weight_test(m, w):
    def charge(x):
        return int(x[2] == m) - int(x[1] == m)

    basis = {
        d: (
            [(d, i, j) for i in range(m) for j in range(m)]
            if d % 2 == 0
            else [(d, i, m) for i in range(m)] + [(d, m, i) for i in range(m)]
        )
        for d in range(1, w + 1)
    }

    def inputs(t, remaining, last=None):
        if not t:
            if remaining == 0:
                yield ()
            return
        lo = last[0] if last else 1
        for d in range(lo, remaining // t + 1):
            if t == 1 and d != remaining:
                continue
            for x in basis[d]:
                if last and x <= last:
                    continue
                for r in inputs(t - 1, remaining - d, x):
                    yield (x,) + r

    pairs = [p for p in inputs(2, w) if not sum(map(charge, p))]
    idx = {p: i for i, p in enumerate(pairs)}
    D = [bracket(m, x, y) for x, y in pairs]
    r1 = rank(D)
    stats = [0]

    def jacobi():
        for x, y, z in inputs(3, w):
            if charge(x) + charge(y) + charge(z):
                continue
            stats[0] += 1
            row = defaultdict(int)
            for a, b, c in ((x, y, z), (y, z, x), (z, x, y)):
                for k, f in bracket(m, a, b).items():
                    if k < c:
                        row[idx[k, c]] += f
                    if k > c:
                        row[idx[c, k]] -= f
            check = defaultdict(int)
            for i, f in row.items():
                for h, t in D[i].items():
                    check[h] += f * t
            assert not any(check.values())
            yield row

    r2 = rank(jacobi())
    assert r1 == m * m and len(pairs) == r1 + r2
    return dict(
        m=m,
        weight=w,
        neutral_C2=len(pairs),
        neutral_C3=stats[0],
        rank_d2=r1,
        rank_d3=r2,
        neutral_H2=len(pairs) - r1 - r2,
    )


def charged_test(m):
    W = [(1, i, m) for i in range(m)] + [(1, m, i) for i in range(m)]
    rs = rank([bracket(m, *z) for z in combinations(W, 2)])
    dim = comb(2 * m, 2) - rs
    assert dim == m * (m - 1) > 0
    assert all(not bracket(m, x, y) for x, y in combinations(W[:m], 2))
    return dict(m=m, all_weight_two_H2=dim, charged_plus=comb(m, 2), charged_minus=comb(m, 2))


def run_jets():
    return dict(
        neutral=[
            weight_test(m, w) for m, hi in [(2, 12), (4, 8), (6, 4)] for w in range(2, hi + 1, 2)
        ],
        charged=[charged_test(m) for m in (2, 4, 6)],
    )
