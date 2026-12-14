"""The nonloop algebra B and its periodic resolution.

Paths are written in composition order. A normal path is encoded by its
endpoints, length, and edge label. -2 denotes a vertex and -1 a mixed walk.
All checks are over Q. Exactness for arbitrarily high internal degree reduces
to two parities when every prefix has length at least four.
"""

import argparse
from fractions import Fraction
from functools import cache
from itertools import product

import sympy as sp
from certificate import solve, store_or_compare
from linear import inc

I = (0, 4)
J = (1, 2, 3)
V = tuple(range(5))
edge = list(product(I, J))


def side(i):
    return I if i in I else J


def other(i):
    return J if i in I else I


def sigma(i):
    return 4 - i if i in I else i


@cache
def basis(i, k, d):
    if d < 0 or (i in I) != (bool(d % 2) ^ (k in I)):
        return ()
    if d == 0:
        return ((i, i, 0, -2),) if i == k else ()
    y = tuple((i, k, d, z) for z, p in enumerate(edge) if i in p and k in p)
    return y + (((i, k, d, -1),) if d >= 3 or (d == 2 and i != k) else ())


def path(i, k, d=1):
    y = basis(i, k, d)
    assert y and (len(y) == 1 or y[-1][-1] == -1)
    return y[-1]


def compose(p, q):
    i, j, d, a = p
    k, l, e, b = q
    assert j == k
    if not d:
        return q
    if not e:
        return p
    return (i, l, d + e, a if a == b else -1)


def ret(i, j):
    return compose(path(i, j), path(j, i))


def p0(i):
    return ((i, 0),)


@cache
def terms(i, n):
    if n == 0:
        return p0(i)
    if n >= 8:
        return tuple((j, d + 12) for j, d in terms(sigma(i), n - 7))
    k = sigma(i)
    a, b = (u for u in J if u != i) if i in J else (k, k)
    return {
        1: tuple((j, 1) for j in other(i)),
        2: ((a, 2), (b, 2)),
        3: ((k, 4),),
        4: ((i, 6),),
        5: ((a if i in J else i, 8), (b if i in J else i, 8)),
        6: tuple((j, 9) for j in other(i)),
        7: ((k, 10), (k, 12)),
    }[n]


def mono(*ps):
    x = {}
    for row, p, v in ps:
        if v:
            inc(x, (row, p), v)
    return x


@cache
def diff(i, n):
    if n >= 9:
        return diff(sigma(i), n - 7)
    k = sigma(i)
    nbr = other(i)
    signs = (1, 1, 1) if i in I else (1, -1)
    if n == 1:
        return tuple(mono((0, path(j, i), 1)) for j in nbr)
    if n == 7:
        return tuple(
            mono(*((r, path(k, j, d), signs[r]) for r, j in enumerate(nbr))) for d in (1, 3)
        )
    if n == 8:
        return tuple(mono((0, path(j, k, 3), -1), (1, path(j, k), 1)) for j in nbr)
    if i in J:
        a, b = [j for j in J if j != i]
        return {
            2: tuple(mono((0, path(x, 0), 1), (1, path(x, 4), -1)) for x in (a, b)),
            3: (mono((0, path(i, a, 2), 1), (1, path(i, b, 2), -1)),),
            4: (mono((0, ret(i, 0), 1), (0, ret(i, 4), -1)),),
            5: tuple(mono((0, path(x, i, 2), 1)) for x in (a, b)),
            6: tuple(mono((0, path(x, a), 1), (1, path(x, b), -1)) for x in I),
        }[n]
    # w_j=e_{j+1}-e_{j+2} in the sum-zero plane, with cyclic indices.
    W = ((0, 1, -1), (-1, 0, 1))
    v = ((1, 0), (0, 1), (-1, -1))
    return {
        2: tuple(mono(*((a, path(k, j), b[a]) for a, j in enumerate(J))) for b in W),
        3: (mono(*((a, ret(k, j), v[r][a]) for r, j in enumerate(J) for a in range(2))),),
        4: (mono((0, path(i, k, 2), 1)),),
        5: tuple(mono(*((0, ret(i, j), b[a]) for a, j in enumerate(J))) for b in W),
        6: tuple(mono(*((a, path(j, i), v[r][a]) for a in range(2))) for r, j in enumerate(J)),
    }[n]


def apply(cols, y):
    z = {}
    for (p, w), t in y.items():
        for (r, v), s in cols[p].items():
            inc(z, (r, compose(w, v)), t * s)
    return z


@cache
def vectors(i, n, u, d):
    return tuple((r, w) for r, (j, b) in enumerate(terms(i, n)) for w in basis(u, j, d - b))


@cache
def dm(i, n, u, d):
    rows = vectors(i, n - 1, u, d)
    keys = vectors(i, n, u, d)
    D = sp.zeros(len(rows), len(keys))
    for j, a in enumerate(keys):
        for k, v in apply(diff(i, n), {a: 1}).items():
            D[rows.index(k), j] = v
    return D


def exact():
    cases = {}
    for i in V:
        # Verify the two representatives explicitly at the level of component matrices.
        for n in range(1, 10):
            assert len(diff(i, n)) == len(terms(i, n))
            for j, z in enumerate(diff(i, n)):
                u, d = terms(i, n)[j]
                assert z and set(z) <= set(vectors(i, n - 1, u, d))
                assert all(w[2] > 0 for r, w in z)
                if n > 1:
                    assert not apply(diff(i, n - 1), z)
        if i not in (0, 1):
            continue
        for n in range(9):
            N = max(q for k in range(max(n - 1, 0), n + 2) for _, q in terms(i, k)) + 4
            for u in V:
                for d in range(N + 2):
                    Z = dm(i, n + 1, u, d)
                    D = dm(i, n, u, d) if n else sp.zeros(0, Z.rows)
                    size = Z.rows
                    assert D.cols == size and (D * Z).is_zero_matrix
                    r0 = D.to_DM().rank()
                    r1 = Z.to_DM().rank()
                    assert r0 + r1 + int(n == d == 0 and u == i) == size, (i, n, u, d, r0, r1, size)
                    if size:
                        cases[f"{i},{n},{u},{d}"] = [size, r0, r1]
                    if d >= N:
                        assert Z == dm(i, n + 1, u, d + 2)
                        if n:
                            assert D == dm(i, n, u, d + 2)
    return cases


@cache
def lift(i, r, p, s):
    # Lift projection p of P_r(S_i) to P_s(S_v). All maps have internal shift -d.
    v, d = terms(i, r)[p]
    if s == 0:
        return tuple(mono((0, path(v, v, 0), 1)) if a == p else {} for a in range(len(terms(i, r))))
    prev = lift(i, r, p, s - 1)
    out = []
    for j, z in enumerate(diff(i, r + s)):
        u, total = terms(i, r + s)[j]
        target = apply(prev, z)
        nn = total - d
        rows = vectors(v, s - 1, u, nn)
        Y = sp.zeros(len(rows), 1)
        for c, t in target.items():
            Y[rows.index(c), 0] = t
        sol = solve(dm(v, s, u, nn), Y)
        ans = {k: Fraction(a) for k, a in zip(vectors(v, s, u, nn), sol, strict=True) if a}
        assert apply(diff(v, s), ans) == target
        out.append(ans)
    return tuple(out)


def multiply(i, r, p, s, a):
    v, d = terms(i, r)[p]
    u, t = terms(v, s)[a]
    L = lift(i, r, p, s)
    return [z.get((a, path(u, u, 0)), 0) for z in L]


def products():
    out = {}
    for i in V:
        for r in range(1, 8):
            for j, (v, d) in enumerate(terms(i, r)):
                for s in range(1, 8):
                    for a, (u, t) in enumerate(terms(v, s)):
                        val = multiply(i, r, j, s, a)
                        for c, (w, h) in zip(val, terms(i, r + s), strict=True):
                            if c:
                                assert w == u and h == d + t
                        if any(val):
                            out[f"{i},{r},{j},{s},{a}"] = [u, v, d + t, list(map(str, val))]
    return out


def cycles(i, n):
    return [i for i in terms(i, n)]


def output():
    checks = exact()
    prods = products()
    return dict(
        component_key="source,homological degree,target,internal degree",
        component_value="dimension, outgoing rank, incoming rank",
        components=checks,
        product_key="source,right degree,right generator,left degree,left generator",
        product_value="target,intermediate,total internal degree,coordinates in the target resolution",
        period="P(q+7,v)=P(q,sigma(v))[12] for q>=1. sigma interchanges A,D.",
        initial_terms={i: [terms(i, j) for j in range(9)] for i in V},
        nonzero_base_products=prods,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/contraction.json", output(), opt.save)
