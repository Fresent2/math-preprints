"""Four auxiliary squares, and third-order arcs annihilating the surplus self classes.
Check the cubic lifts independently, with no appeal to adjoint symmetry.
"""

import argparse
from itertools import product

import sympy as sp
from certificate import solve, store_or_compare
from coordinates import e_ratio, setup
from five import digest, empty, verify_orders
from linear import (
    Module,
    Pair,
    Q,
    add,
    arrcomb,
    cup,
    dense,
    null,
    traceless,
    verify_mod,
    writearr,
)


def polar(B, C, i, k):
    return add(
        *(
            cup(x, y)
            for (a, b), x in B.items()
            for (h, z), y in C.items()
            if a == i and b == h and z == k
        )
    )


def arc(X, ar, z, i):
    nodes = [1, i, z, 5]
    inds = list(product(nodes, repeat=2))
    R = {(j, k): Pair(X[j], X[k]) for j, k in inds}
    c = Q(e_ratio(X, ar, z, 1, i, 5))
    d = Q(e_ratio(X, ar, 5, i, 1, z))
    b = Q(e_ratio(X, ar, i, 5, 1, z)) / c
    S = {(z, i): 1, (i, z): b, (z, 5): c, (5, z): d}
    U = {p: arrcomb([ar[p]], [S.get(p, 1)]) for p in inds if p in ar and p[0] != p[1]}
    assert len(U) == 8
    Y = {}
    for p, D in R.items():
        u = polar(U, U, *p)
        if not u:
            continue
        sol = solve(D.d1, -D.two([u]))
        Y[p] = arrcomb(D.c1, sol[:, 0])

    # Impose the entire projected cubic equation on the two adjustable loop parameters.
    def cub(V, p):
        return add(polar(U, V, *p), polar(V, U, *p))

    H = [{(k, k): ar[k, k]} for k in (i, 5)]
    cols = []
    for p, D in R.items():
        Z = null(D.d1.T).T
        cols.append(Z * D.two([cub(g, p) for g in H + [Y]]))
    mat = sp.Matrix.vstack(*cols)
    assert mat[:, :2].rank() == 2
    q = solve(mat[:, :2], -mat[:, 2])
    for t, k in zip(q, [i, 5], strict=True):
        Y[k, k] = arrcomb([Y.get((k, k), empty), ar[k, k]], [1, t])
    Z = {}
    for p, D in R.items():
        u = cub(Y, p)
        if u:
            sol = solve(D.d1, -D.two([u]))
            Z[p] = arrcomb(D.c1, sol[:, 0])
    verify_orders(X, {1: U, 2: Y, 3: Z}, 3)
    return dict(
        sign=z,
        hub=i,
        scale=[str(v) for v in S.values()],
        system=dense(mat),
        solution=dense(q),
        arc_hashes=[digest(m) for m in [U, Y, Z]],
        order_two={str(p): writearr(v) for p, v in Y.items()},
        order_three={str(p): writearr(v) for p, v in Z.items()},
    ), S


def run(X, A, sign):
    all_cases = []
    tests = []
    for z in [2, 3]:
        t = z - 1 - int(sign < 0)
        B = Module("B" + str(z), 8, X[0].g, arrcomb([X[0].g], [t]))
        verify_mod(B)
        Z = X + [B]
        ar = dict(A)
        for j in range(6):
            for p in {(5, j), (j, 5)}:
                D = Pair(Z[p[0]], Z[p[1]])
                h = D.b1()
                assert len(h) == int(j in (1, z, 5))
                if j in (1, z):
                    ar[p] = h[0]
        ar[5, 5] = traceless(B.g)
        S = {}
        for i in (0, 4):
            d, a = arc(Z, ar, z, i)
            all_cases.append(d)
            S[i] = a
        for j, k in ((1, z), (z, 1)):
            # Leading path coefficients along (A,B), (D,B), and the five-site family.
            M = sp.zeros(3)
            hubs = (0, 4, 5)
            for r, i in enumerate((0, 4)):
                for c, h in enumerate(hubs):
                    if h in (i, 5):
                        M[r, c] = S[i].get((j, h), 1) * S[i].get((h, k), 1)
            M[2, 0] = M[2, 1] = 1
            D = Pair(Z[j], Z[k])
            f = null(D.d1.T).T * D.two([cup(ar[j, h], ar[h, k]) for h in hubs])
            assert f.rank() == 1 and all(f[0, a] for a in range(3))
            assert (M * f.T).is_zero_matrix and M[:2, :2].det() and M.rank() == 2
            tests.append(dict(nodes=[j, k], vectors=dense(M), relation=dense(f)))
    return dict(sign=sign, squares=all_cases, incidence_tests=tests)


def execute():
    return [run(X, A, s) for (X, A), s in zip(setup(), (1, -1), strict=True)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/squares.json", execute(), opt.save)
