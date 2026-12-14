"""Additional tests on the next differential. Highest components in simple-root coordinates."""

from functools import cache

from identities import evaluate
from jsyz import jm, terms
from linear import E, F, H, Module, add, arrcomb, dact, mul, scale, sub
from products import deriv_L, eta_data
from table import TABLE

JLs = [terms({(w, r): c for w, r, c in row}) for row in TABLE]


@cache
def bigJ(S):
    b = jm(S)
    return Module(S.name, S.n, S.g, arrcomb([b.b], [2]))


def d2_table(S, T, x):
    return [evaluate(bigJ(S), bigJ(T), L, x) for L in JLs]


def eta3(X, A, i, k):
    assert (i, k) in A and (i in (0, 4) or k in (0, 4))
    j = i if i in (0, 4) else k
    y, z = eta_data(X, A, j)
    return [
        deriv_L(bigJ(X[i]), bigJ(X[j]), bigJ(X[k]), L, arrcomb([A[i, k]], [2]), z, j == k)
        for L in JLs
    ]


def c33(S, M, T, x, z, left):
    def J(a, Z):
        if left:
            return scale(2, mul(x[a], Z))
        else:
            return scale(-2, mul(Z, x[a]))

    r, s = z
    P, Q = (M, T) if left else (S, M)
    u = dact(P.g[1, 0], Q.g[1, 0], r)
    v = dact(P.g[2, 1], Q.g[2, 1], s)
    return sub(sub(scale(4, J(F, r)), J(H, u)), add(scale(4, J(E, s)), J(H, v)))


s6coeff = [
    0,
    0,
    10,
    -12,
    2,
    0,
    -238,
    -48,
    -90,
    -60,
    1,
    2,
    0,
    -2,
    0,
    12,
    2,
    -10,
    -74,
    -76,
    -24,
    -34,
    0,
    0,
    24,
    0,
    1,
    -11,
    1,
    -12,
]


def get4():
    from syzygy4 import s6cols, s_33
    from table import SWAP

    pos = [(w, r, t) for (w, r), t in zip(s6cols(), s6coeff, strict=True) if t]
    neg = [
        (w.translate(SWAP), r.translate(SWAP), t * (-1) ** w.lower().count("e")) for w, r, t in pos
    ]
    return [terms({(w, r): t for w, r, t in row}) for row in (s_33(), pos, neg)]


def d3_table(S, T, x):
    return [evaluate(bigJ(S), bigJ(T), L, x) for L in get4()]
