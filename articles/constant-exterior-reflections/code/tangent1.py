"""Tangent spaces to the coefficient equations at exact orbit representatives."""

from exterior import *
from fractions import Fraction as F


def echelon(columns, keep=False):
    piv = {}
    rel = []
    for j, v in enumerate(columns):
        y = dict(v)
        combo = {j: 1}
        while y:
            a = min(y)
            c = y.pop(a)
            if a not in piv:
                piv[a] = (
                    {k: F(x, c) for k, x in y.items()},
                    {k: F(x, c) for k, x in combo.items()} if keep else {},
                )
                break
            for X, V in ((y, piv[a][0]), (combo, piv[a][1])):
                for k, t in V.items():
                    z = X.get(k, 0) - c * t
                    if z:
                        X[k] = z
                    else:
                        X.pop(k, None)
        else:
            if keep:
                rel.append(combo)
    return len(piv), rel


def products(m):
    """Pre-index a fixed sparse matrix for left and right multiplication."""
    row = defaultdict(list)
    col = defaultdict(list)
    for (i, j), x in m.items():
        col[j].append((i, x))
        row[i].append((j, x))

    def left(Z):
        val = defaultdict(int)
        for (k, j), x in Z.items():
            for i, y in col.get(k, ()):
                val[i, j] += x * y
        return {k: x for k, x in val.items() if x}

    def right(Z):
        val = defaultdict(int)
        for (i, k), x in Z.items():
            for j, y in row.get(k, ()):
                val[i, j] += x * y
        return {k: x for k, x in val.items() if x}

    return left, right


def diff(n, K):
    d = comb(n, 2)
    I = ident(d)
    P = flip(d)
    C = plus(scale(2, ident(d * d)), P, scale(-1, bulk(n)[1]))
    CK = mul(C, kron(I, K, d))
    KC = mul(kron(K, I, d), C)
    CL, CR = products(C)
    KCL = products(KC)[0]
    CKR = products(CK)[1]
    for i in range(d):
        for j in range(d):
            H = {(i, j): 1}
            A = plus(mul(H, K), mul(K, H))
            A = plus(A, scale(-A.get((0, 0), 0), I))
            if C:
                L = plus(kron(H, K, d), kron(K, H, d))
                D = plus(CL(L), scale(-1, CR(L)))
                T = plus(CKR(kron(H, I, d)), KCL(kron(I, H, d)))
                Q = {(y % d * d + y // d, x % d * d + x // d): v for (y, x), v in T.items()}
                B = plus(T, scale(-1, Q))
                E = plus(CL(T), scale(-1, CR(Q)))
            else:
                B = D = E = {}
            yield {(c, i, j): v for c, M in enumerate((A, B, D, E)) for (i, j), v in M.items()}


def tangent(n, K, save=False):
    d = comb(n, 2)
    m, Q = echelon(diff(n, K), save)
    lie_orbit = [K]
    for a in range(n):
        for b in range(n):
            H = lie(n, {(a, b): 1})
            lie_orbit.append(plus(mul(H, K), scale(-1, mul(K, H))))
    t = echelon(lie_orbit)[0]
    assert t <= d * d - m
    data = dict(n=n, jacobian_rank=m, tangent=d * d - m, orbit_cone=t)
    if save and d * d - m > t:
        for v in Q:
            M = {divmod(i, d): x for i, x in v.items()}
            if echelon(lie_orbit + [M])[0] > t:
                data["transverse"] = [[a, b, str(x)] for (a, b), x in M.items()]
                assert not re(d, bulk(n), [K])
                assert re(d, bulk(n), [plus(K, M)]) == re(d, bulk(n), [M])
                break
    return data
