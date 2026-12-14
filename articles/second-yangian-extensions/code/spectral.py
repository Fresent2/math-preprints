"""Polynomial relative differentials when the target is translated by z.
Certify Smith factors by unimodular transformations over QQ[z]. The fourth
differential uses two relatively prime entries in the internal Hom resolution.
"""

import argparse
from itertools import product

import sympy as sp
from certificate import store_or_compare
from coordinates import setup
from fourth import bigJ, d2_table, d3_table, get4
from higher import make4
from linear import (
    E,
    H,
    Pair,
    arrcomb,
    comb,
    coord,
    cup,
    dact,
    dense,
    highest,
    pairvec,
    relpair,
)
from massey import cup3
from products import deriv_L
from sympy.polys.matrices.normalforms import smith_normal_decomp
from top import Jout, top_form

z = sp.Symbol("z")
K = sp.QQ.poly_ring(z)
d = [1, 0, 2, 2, 1]
I = (0, 4)
C = (2, 3)


def smith(A):
    if not A.cols or not A.rows or A.is_zero_matrix:
        return [], dict(matrix=dense(A), diagonal=[], identity=True)
    X = A.to_DM().convert_to(K)
    D, L, R = smith_normal_decomp(X)
    assert L * X * R == D
    DL, DR = L.det(), R.det()
    assert DL and DR and DL.degree() <= 0 and DR.degree() <= 0
    M = D.to_Matrix()
    assert all(M[i, j] == 0 for i, j in product(range(M.rows), range(M.cols)) if i != j)
    f = []
    for t in M.diagonal():
        if t:
            a = sp.Poly(t, z).monic()
            if f:
                assert sp.rem(a, sp.Poly(f[-1], z)) == 0
            f.append(sp.factor(a.as_expr()))
    return f, dict(
        matrix=dense(A),
        diagonal=list(map(str, f)),
        raw_diagonal=[str(t) for t in M.diagonal()],
        left=dense(L.to_Matrix()),
        right=dense(R.to_Matrix()),
        dets=[str(DL), str(DR)],
    )


def fit(B):
    # Consecutive samples 0,+1,-1 determine all polynomials of degree at most two.
    F = (B[0] + z * (B[1] - B[2]) / 2 + z * z * ((B[1] + B[2]) / 2 - B[0])).applyfunc(sp.expand)
    assert F.subs(z, 2) == B[3]
    return F


def top60(S, T):
    (v,) = highest(S, T, (4, -2, -2))
    (w,) = highest(S, T, (2, 2, -4))

    def a(x):
        return Jout(S, T, E, x)

    def e(x):
        return Jout(S, T, H, x)

    def c(x):
        return dact(S.g[2, 1], T.g[2, 1], x)

    u = comb([a(a(w)), e(a(c(w))), a(e(c(w))), e(e(c(c(w))))], [30, 5, 5, 1])
    f = top_form(S, T, v)
    assert (set(f) | set(u)) <= {(0, 26)}
    return sp.Matrix([[f.get((0, 26), 0), u.get((0, 26), 0)]])


def quart(S, M, T, x, w):
    return [deriv_L(bigJ(S), bigJ(M), bigJ(T), L, arrcomb([x], [2]), w) for L in get4()]


def through(i, k, X, A, sh, C4):
    # Every path is directed from k to O to i. Insert A between O and a sign.
    S, T = sh[i], X[k]
    V = Pair(S, T)
    n = d[i] + d[k]
    if not n:
        return sp.eye(1)
    if n == 1:
        return V.one([A[i, k]])
    if n == 2:
        j = 0 if 1 in (i, k) else 1
        return V.two([cup(A[i, j], A[j, k])])
    if i in I:
        v = cup3(S, X[1], T, A[i, 1], relpair(A[1, 0], A[0, k]))
    elif k in I:
        v = cup3(S, sh[0], T, A[i, 0], relpair(A[0, 1], A[1, k]))
    else:
        v = cup3(sh[0], X[1], T, A[0, 1], relpair(A[1, 0], A[0, k]))
        w = quart(S, sh[0], T, A[i, 0], v)
        return coord(C4, [pairvec(w)])
    return V.three([pairvec(v)])


def c4space(S, T):
    Z = []
    for u, w in enumerate([(3, 0, -3), (4, -2, -2), (2, 2, -4)]):
        for y in highest(S, T, w):
            col = [{}, {}, {}]
            col[u] = y
            Z.append(pairvec(col))
    return Z


def sample(i, k, X, A, sh, C4):
    S, T = sh[i], X[k]
    V = Pair(S, T)
    D2 = V.three([pairvec(d2_table(S, T, t)) for t in V.c2])
    D3 = coord(C4, [pairvec(d3_table(S, T, t)) for t in V.c3])
    Z = through(i, k, X, A, sh, C4)
    return [V.d0, V.d1, D2, D3, Z]


def factors(f):
    return sp.factor(sp.prod(f))


def block(i, k, X, A, lifts):
    S, T = X[i], X[k]
    F = c4space(S, T)
    data = [sample(i, k, X, A, sh, F) for sh in lifts]
    A0, A1, A2, A3, U = [fit(c) for c in zip(*data, strict=True)]
    D = [A0, A1, A2, A3]
    for left, right in zip(D[1:], D):
        assert all(sp.expand(s) == 0 for s in left * right)
    n = d[i] + d[k]
    if n < 4:
        assert all(sp.expand(s) == 0 for s in D[n] * U)
    res = {}
    if i == k == 4:
        Z = fit([top60(sh[4], T) for sh in lifts])
        assert all(
            sp.expand(a) == 0
            for a in Z - sp.Matrix([[672 * (z + 1) * (z + 2), 672 * (z - 1) * (z - 2)]])
        )
        assert sp.Poly(sp.gcd(Z[0], Z[1]), z).monic().as_expr() == 1
        res["last_map_60_06"] = dense(Z)
    if i in C and k in C:
        raw = coord(F, [pairvec(make4(X, A, i, k)[0])])
        # make4 uses the raw representative for minus x eta x.
        rel = sp.factor(-U[0] / raw[0])
        assert rel == (z if i == k else sp.factor(z * (1 - z)) if i == 2 else z * (1 + z))
        res["relative_to_x_eta_x"] = str(rel)
    fs = []
    wit = []
    for M in D:
        f, v = smith(M)
        fs.append(f)
        wit.append(v)
    top = int(i == k == 4)
    ranks = [0, *map(len, fs), top, 0]
    dims = [A0.cols, *[a.rows for a in D], top]
    generic = [a - ranks[t] - ranks[t + 1] for t, a in enumerate(dims)]
    assert generic == [int(t == n) for t in range(6)]
    B = D[n - 1] if n else sp.zeros(1, 0)
    aug, stats = smith(B.row_join(U))
    assert len(aug) == ranks[n] + 1
    idx = sp.cancel(factors(aug) / (factors(fs[n - 1]) if n else 1))
    assert sp.denom(idx).is_number
    tors = sp.cancel(factors(fs[0] + fs[2]) / factors(fs[1] + fs[3]))
    assert sp.cancel(idx ** ((-1) ** n) - tors) == 0
    assert all(sp.Poly(a, z).sqf_part().monic() == sp.Poly(a, z).monic() for f in fs for a in f)
    poles = sorted({p for f in fs for a in f for p in sp.roots(a, z)})
    jumps = {}
    for y in poles:
        counts = [0, *[sum(int(a.subs(z, y) == 0) for a in f) for f in fs], 0, 0]
        jumps[str(y)] = [a + counts[t] + counts[t + 1] for t, a in enumerate(generic)]
    res.update(
        C=dims,
        smith=wit,
        rank_generic=ranks[1:-1],
        nonunit={
            t: [str(a) for a in f if a != 1] for t, f in enumerate(fs) if any(a != 1 for a in f)
        },
        generic=generic,
        jumps=jumps,
        via_O_degree=n,
        via_O=dense(U),
        augmented=stats,
        via_O_index=str(sp.factor(idx)),
        alternating_torsion=str(sp.factor(tors)),
    )
    return res


def execute():
    (X, A), _ = setup()
    shifts = [[S.shift(t) for S in X] for t in [0, 1, -1, 2]]
    blocks = {}
    for i, k in product(range(5), repeat=2):
        r = block(i, k, X, A, shifts)
        print(i, k, r["nonunit"], r["via_O_index"], flush=True)
        blocks[f"{i},{k}"] = r
    return dict(variable="z is added to the target parameter", blocks=blocks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/spectral.json", execute(), opt.save)
