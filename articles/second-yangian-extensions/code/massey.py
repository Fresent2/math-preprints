"""Lifts of length-two paths to a two-step coefficient module."""

from certificate import solve
from fourth import JLs, bigJ, d2_table, d3_table
from linear import (
    IJ,
    Module,
    Pair,
    add,
    arrcomb,
    comb,
    cup,
    deriv,
    matrix,
    pairvec,
    relpair,
    verify_mod,
)
from products import deriv_L


def blockmat(X, Y, T, n):
    return (
        dict(X)
        | {(i, n + j): v for (i, j), v in Y.items()}
        | {(n + i, n + j): v for (i, j), v in T.items()}
    )


def ext(S, T, y):
    v = Module(
        f"({S.name} <- {T.name})",
        S.n + T.n,
        {p: blockmat(S.g[p], {}, T.g[p], S.n) for p in IJ},
        {p: blockmat(S.b[p], y[p], T.b[p], S.n) for p in IJ},
    )
    verify_mod(v)
    return v


def cup3(S, M, T, x, z, left=True):
    return [deriv_L(bigJ(S), bigJ(M), bigJ(T), L, arrcomb([x], [2]), z, left) for L in JLs]


def zsolve(S, T, z):
    p = Pair(S, T)
    cols = [pairvec(d2_table(S, T, x)) for x in p.c2]
    a = matrix(cols + [pairvec(z)])
    v = solve(a[:, :-1], -a[:, -1:])
    return [comb([y[t] for y in p.c2], v) for t in (0, 1)]


def pad(r, k):
    return {(i + k, j): u for (i, j), u in r.items()}


def hpad(r, k):
    return {(i, j + k): u for (i, j), u in r.items()}


def theta(X, A, i, j, k, w):
    S, M, T = X[i], X[j], X[k]
    x, y = A[i, j], A[j, i]
    z = relpair(A[i, w], A[w, k])
    E0 = ext(M, S, y)
    q = cup3(M, S, T, y, z)
    corner = zsolve(M, T, q)
    Z = [add(u, pad(v, M.n)) for u, v in zip(corner, z)]
    assert not any(d2_table(E0, T, Z))
    p = Pair(S, S)
    xx = arrcomb(p.c1, solve(p.d1, -p.two([cup(x, y)])))
    U = {a: add(x[a], hpad(xx[a], M.n)) for a in IJ}
    assert not deriv(S, E0, U)
    result = cup3(S, E0, T, U, Z)
    assert not any(d3_table(S, T, result))
    return result
