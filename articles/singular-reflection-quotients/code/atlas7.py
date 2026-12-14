"""Finite simple modules, projective degree and canonical multiplication charts."""

from exterior import *
from fractions import Fraction
from itertools import product
from math import comb
import sympy as sp
import hashlib, json


def indep(D):
    pivots = {}
    for column in D:
        row = dict(column)
        while row:
            k = min(row)
            if k not in pivots:
                t = row.pop(k)
                pivots[k] = {i: Fraction(x, t) for i, x in row.items()}
                break
            t = row.pop(k)
            for i, x in pivots[k].items():
                z = row.get(i, 0) - t * x
                if z:
                    row[i] = z
                else:
                    row.pop(i, None)
    return len(pivots)


def generators(n, b, W):
    return [
        {(k % b, l % b): c for (k, l), c in A.items() if k // b == i and l // b == j}
        for A in W
        for i, j in product(range(n), repeat=2)
    ]


def chart(n, b, W):
    X = generators(n, b, W)
    basis = [ident(b)]
    words = [[]]
    cursor = 0
    while len(basis) < b * b and cursor < len(basis):
        Y = basis[cursor]
        for i, A in enumerate(X):
            Z = mul(Y, A)
            if indep(basis + [Z]) > len(basis):
                basis.append(Z)
                words.append(words[cursor] + [i])
            if len(basis) == b * b:
                break
        cursor += 1
    if len(basis) < b * b:
        return len(basis)
    mat = sp.Matrix(b * b, b * b, lambda i, j: basis[j].get(divmod(i, b), 0))
    inverse = mat.inv()

    def coord(T):
        return list(map(str, inverse * sp.Matrix([T.get(divmod(k, b), 0) for k in range(b * b)])))

    structure = [[coord(mul(A, B)) for B in basis] for A in basis]
    return dict(words=words, table=structure, generators=list(map(coord, X)))


def leg(M, n, b, t):
    X = {}
    for (i, j), v in M.items():
        r, c = i // b, j // b
        for h in range(n):
            p, q = (r * n + h, c * n + h) if t == 1 else (h * n + r, h * n + c)
            X[p * b + i % b, q * b + j % b] = v
    return X


def linrank(n, b, R, W, at):
    X = polyplus(
        {(0, 0): plus(scale(at, kron(R[1], ident(b), b)), kron(R[0], ident(b), b))},
        {(0, 1): scale(-1, kron(R[1], ident(b), b))},
    )
    Y = polyplus({(0, 0): X[0, 0]}, {(0, 1): kron(R[1], ident(b), b)})
    T = {(0, i): leg(A, n, b, 2) for i, A in enumerate(W)}
    YT = prod(Y, T)
    TY = prod(T, Y)

    def col(i, j):
        F = {(0, 0): leg({(i, j): 1}, n, b, 1)}
        A = polyplus(prod(X, F, YT), pscale(-1, prod(TY, F, X)))
        return {(k, r, c): z for (a, k), M in A.items() for (r, c), z in M.items()}

    return indep(col(i, j) for i, j in product(range(n * b), repeat=2))


def run(n, p, a=3, xi=7):
    b = n
    J = {(i, n - p + i): 1 for i in range(p)}
    G = kron(J, ident(b), b)
    I = ident(n * b)
    P = flip(n)
    L = plus(P, scale(-a, I))
    M = plus(P, scale(a, I))
    R = [P, I]
    W = prod({(0, 0): L, (1, 0): I}, {(1, 0): G, (0, 0): scale(xi, I)}, {(0, 0): M, (1, 0): I})
    W = [W.get((j, 0), {}) for j in range(4)]
    assert W[-1] == G
    # Scalar product of x^3 W(1/x) and the reversed argument.
    prod0 = prod(
        {(i, 0): A for i, A in enumerate(W)},
        {(i, 0): scale((-1) ** i, A) for i, A in enumerate(W)},
    )
    assert all(A == scale(A[0, 0], I) for A in prod0.values())
    assert prod0[4, 0][0, 0] == xi**2
    z = sp.Symbol("z")
    g = sp.Poly(0, z)
    for i, j in product(range(n * b), repeat=2):
        g = sp.gcd(g, sp.Poly(sum(A.get((i, j), 0) * z**q for q, A in enumerate(W)), z))
    assert g.degree() == 0
    chart1 = chart(n, b, W)
    assert isinstance(chart1, dict)
    U = plus(ident(b), {(0, b - 1): 2})
    inv = plus(ident(b), {(0, b - 1): -2})
    X = kron(ident(n), U, b)
    Y = kron(ident(n), inv, b)
    chart2 = chart(n, b, [mul(X, mul(A, Y)) for A in W])
    assert chart1 == chart2
    r = linrank(n, b, R, W, 13)
    assert r == (n * b) ** 2 - 1
    # Direct sum of two identical blocks is reducible. It fails the chart.
    twice = [kron(A, ident(2), 2) for A in W]
    assert chart(n, 2 * b, twice) == b * b
    r2 = linrank(n, 2 * b, R, twice, 13) if n == 2 else None
    if r2 is not None:
        assert r2 == (2 * b * n) ** 2 - 4
    return W, dict(
        n=n,
        p=p,
        b=b,
        centre=a,
        alpha=xi,
        primitive_degree=3,
        degree_bound=2 * ((n * b) ** 2 - 1),
        fixed_u=13,
        mixed_rank=r,
        chart=chart1,
        reducible_rank=r2,
        z2=-(xi**2),
    )
