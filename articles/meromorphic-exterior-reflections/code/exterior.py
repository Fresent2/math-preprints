"""Exact sparse operations on bivariate polynomials. All indices are zero based.
A matrix is a dict (row,column) -> Python integer, a polynomial a dict
(u degree, v degree) -> matrix. No floating point or modular arithmetic.
"""

from itertools import combinations, permutations
from functools import cache
from collections import defaultdict
from math import comb


def plus(*mats):
    out = defaultdict(int)
    for m in mats:
        for k, z in m.items():
            out[k] += z
    return {k: z for k, z in out.items() if z}


def scale(c, m):
    return {k: c * z for k, z in m.items() if c * z}


def tr(m):
    return {(i, j): z for (j, i), z in m.items()}


def ident(n):
    return {(i, i): 1 for i in range(n)}


def kron(m, n, r, c=None):
    if c is None:
        c = r
    return {(i * r + k, j * c + l): v * w for (i, j), v in m.items() for (k, l), w in n.items()}


def mul(a, b):
    data = defaultdict(list)
    for (k, j), v in b.items():
        data[k].append((j, v))
    out = defaultdict(int)
    for (i, k), v in a.items():
        for j, w in data[k]:
            out[i, j] += v * w
    return {k: v for k, v in out.items() if v}


def polyplus(*terms):
    out = {}
    for p in terms:
        for k, m in p.items():
            if k not in out:
                out[k] = m
            else:
                out[k] = plus(out[k], m)
    return {k: m for k, m in out.items() if m}


def pscale(c, p):
    return {k: scale(c, m) for k, m in p.items() if m and c}


def prod(*terms):
    p = terms[0]
    for q in terms[1:]:
        parts = defaultdict(list)
        for (i, j), a in p.items():
            for (k, l), b in q.items():
                parts[i + k, j + l].append(mul(a, b))
        p = {k: v for k, z in parts.items() if (v := plus(*z))}
    return p


def shift(coeff, sgn=1, offset=0):
    """Substitute s=u+sgn*v+offset in list of constant coefficient matrices."""
    return polyplus(
        *(
            {(i, j): scale(comb(k, i) * comb(k - i, j) * sgn**j * offset ** (k - i - j), m)}
            for k, m in enumerate(coeff)
            for i in range(k + 1)
            for j in range(k - i + 1)
        )
    )


def pval(coeff, t):
    return plus(*(scale(t**i, m) for i, m in enumerate(coeff)))


def flip(d):
    return {(i * d + j, j * d + i): 1 for i in range(d) for j in range(d)}


def sign(p):
    return (-1) ** sum(x > y for i, x in enumerate(p) for y in p[i + 1 :])


def edges(n, k=2):
    return list(combinations(range(n), k))


@cache
def bulk(n):
    """Build P and the wedge coproduct by contraction of each ordered pair."""
    e = edges(n)
    d = len(e)
    C = {}
    for i, (a, b) in enumerate(e):
        for j, (p, q) in enumerate(e):
            s = (a, b, p, q)
            if len(set(s)) != 4:
                continue
            for t in combinations(sorted(s), 2):
                w = tuple(sorted(set(s) - set(t)))
                C[e.index(t) * d + e.index(w), i * d + j] = sign(s) * sign(t + w)
    P = flip(d)
    I = ident(d * d)
    assert mul(C, C) == scale(6, C)
    return [scale(2, P), plus(scale(2, I), P, scale(-1, C)), I]


def re(d, R, K, L=None):
    """Full difference/sum ordered equation on W tensor W."""
    if L is None:
        L = K
    x, y = shift(R, -1), shift(R, 1)
    a = {(i, 0): kron(m, ident(d), d) for i, m in enumerate(K)}
    b = {(0, j): kron(ident(d), m, d) for j, m in enumerate(L)}
    return polyplus(prod(x, a, y, b), pscale(-1, prod(b, y, a, x)))


def exterior(n, H, k=2):
    e = edges(n, k)
    D = {}
    for i, a in enumerate(e):
        for j, b in enumerate(e):
            v = 0
            for rows in permutations(a):
                w = sign(rows)
                for r, c in zip(rows, b):
                    w *= H.get((r, c), 0)
                v += w
            if v:
                D[i, j] = v
    return D


def lie(n, H, k=2):
    e = edges(n, k)
    D = defaultdict(int)
    for j, b in enumerate(e):
        for (r, c), z in H.items():
            if c not in b:
                continue
            w = tuple(r if p == c else p for p in b)
            if len(set(w)) == k:
                D[e.index(tuple(sorted(w))), j] += z * sign(w)
    return {k: z for k, z in D.items() if z}


def corner(n, M):
    e = edges(n)
    return {(e.index((0, i + 1)), e.index((j + 1, n - 1))): -z for (i, j), z in M.items()}


def witness(res):
    if not res:
        return None
    uv = min(res)
    idx = min(res[uv])
    return dict(uv=uv, entry=idx, coefficient=res[uv][idx])


def sym_mat(d, D):
    from sympy import SparseMatrix

    return SparseMatrix(d, d, D)


def serialize_residual(P):
    """Sparse residual rows [u-degree, v-degree, row, column, exact coefficient].
    Zero coefficients (including unlisted powers) are implicit.
    """
    return [
        [u, v, i, j, int(z) if int(z) == z else str(z)]
        for (u, v), A in sorted(P.items())
        for (i, j), z in sorted(A.items())
        if z
    ]
