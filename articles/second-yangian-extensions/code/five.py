"""Balance the 64-dimensional family. Solve and glue six two-vertex families.
Check exact coefficients for a finite jet. The all-orders construction is proved
by duality, the obstruction equation and the normal form in the article.
"""

import argparse
from itertools import product

import rebuild as rb
import sympy as sp
from certificate import inv, solve, store_or_compare
from controls import gram
from coordinates import setup
from linear import (
    IJ,
    Pair,
    Q,
    add,
    arrcomb,
    comb,
    coord,
    cup,
    dact,
    deriv,
    hsh,
    prodmat,
    readarr,
    readmat,
    scale,
    traceless,
    trans,
    vec,
    writearr,
    writemat,
)

V = range(5)
I = (0, 4)
J = (1, 2, 3)
edges = list(product(I, J))
empty = {p: {} for p in IJ}


def norm(Z):
    return traceless(readarr(rb.dump(Z)))


def digest(D):
    return hsh({f"{i},{k}": writearr(v) for (i, k), v in D.items()})


def verify_orders(X, F, order):
    for r in range(1, order + 1):
        defects = {}
        for (i, j), z in F.get(r, {}).items():
            defects[i, j] = deriv(X[i], X[j], z)
        for p in range(1, r):
            for (i, j), a in F.get(p, {}).items():
                for (l, k), b in F.get(r - p, {}).items():
                    if j == l:
                        defects[i, k] = add(defects.get((i, k), {}), cup(a, b))
        assert all(not q for q in defects.values()), (r, [k for k, v in defects.items() if v])


def balanced(X, A):
    x, y, a, b, d = rb.atboth()
    S = sp.SparseMatrix
    F = S(64, 64, {(i, j): rb.Q(c) for i, j, c in d["plus"]["change_of_basis"]})
    R = F.inv()
    G, B, K = rb.tensorbase()
    N = rb.Z(64, 64)
    N[56:, :8] = rb.I(8)
    assert (N * N).nnz() == 0
    for a in IJ:
        g = R * G[a] * F
        assert g * N == N * g
    # First conjugate by 1+hN/3, put h=-9x^2/4, then balance by x,1,x^{-1}.
    L = {a: R * (K[a] + B[a]) * F for a in IJ}
    Y = {a: R * B[a] * F for a in IJ}
    C = [
        L,
        {a: Y[a] + (N * L[a] - L[a] * N) / 3 for a in IJ},
        {a: (N * Y[a] - Y[a] * N) / 3 - N * L[a] * N / 9 for a in IJ},
        {a: -N * Y[a] * N / 9 for a in IJ},
    ]
    degree = [1, 0, 0, 0, -1]
    cuts = [0, 8, 9, 19, 29, 64]
    W = {}
    for j, Z in enumerate(C):
        for i, k in product(V, repeat=2):
            B0 = norm({a: D[cuts[i] : cuts[i + 1], cuts[k] : cuts[k + 1]] for a, D in Z.items()})
            if not vec(B0):
                continue
            z = 2 * j + degree[i] - degree[k]
            assert z >= 0 and (i, k) not in W.get(z, {})
            W.setdefault(z, {})[i, k] = arrcomb([B0], [Q(-9, 4) ** j])
    for i, k in product(V, repeat=2):
        assert W[0].get((i, k), empty) == (X[i].b if i == k else empty)
        assert W[1].get((i, k), empty) == (A.get((i, k), empty) if i != k else empty)
    verify_orders(X, W, 2 * max(W))
    grams = []
    for j, T in enumerate(x):
        tags = d["plus"]["tags"]
        H = gram(T, tags[j:] if j == 4 else [tags[j]])
        grams.append(readmat(rb.ms(H)))
    return W, grams


def dual(M, F, R):
    return {a: prodmat(R, trans(M[a[1], a[0]]), F) for a in IJ}


def edge(X, A, P, gram0, i, j, depth=7):
    gram = {s: gram0[s] for s in (i, j)}
    h = dual(A[j, i], gram[j], inv(gram[i], X[i].n))
    c = Q(coord([vec(h)], [vec(A[i, j])])[0, 0])
    assert c
    gram[j] = scale(c, gram[j])
    R = {k: inv(H, X[k].n) for k, H in gram.items()}

    def tr(k, l, U):
        return dual(U, gram[l], R[k])

    assert tr(i, j, A[j, i]) == A[i, j] and tr(j, i, A[i, j]) == A[j, i]
    L = {1: {(i, j): A[i, j], (j, i): A[j, i]}}
    choices = []
    for r in range(2, depth + 1):

        def obs(k, l):
            return add(
                *(
                    cup(a, b)
                    for t in range(1, r)
                    for (u, s), a in L[t].items()
                    for (v, w), b in L[r - t].items()
                    if (u, w) == (k, l) and s == v
                )
            )

        if r % 2 == 0:
            L[r] = {}
            for k in (i, j):
                D = P[k, k]
                col = obs(k, k)
                if not col:
                    y = empty
                else:
                    a = solve(D.d1, -D.two([col]))
                    y = arrcomb(D.c1, a[:, 0])
                L[r][k, k] = arrcomb([y, tr(k, k, y)], [Q(1, 2)] * 2)
        else:
            D = P[i, j]
            t = Q(0)
            col = obs(i, j)
            if j != 1:
                C = D.two([cup(A[i, i], A[i, j])])
                assert D.d1.row_join(C).rank() == D.d1.rank() + 1
                a = solve(D.d1.row_join(C), -D.two([col]))
                t = Q(a[-1, 0])
                L[r - 1][i, i] = arrcomb([L[r - 1][i, i], A[i, i]], [1, t])
            a = solve(D.d1, -D.two([obs(i, j)]))
            y = arrcomb(D.c1, a[:, 0])
            L[r] = {(i, j): y, (j, i): tr(j, i, y)}
            choices.append(dict(r=r, t=str(t)))
    verify_orders(X, L, depth)
    for p, C in L.items():
        for (k, l), z in C.items():
            assert z == tr(k, l, C[l, k])
    rec = dict(
        edge=[i, j],
        form_scale=str(c),
        adjustments=choices,
        coefficient_hashes={p: digest(z) for p, z in L.items()},
        order_two={s: writearr(L[2][s, s]) for s in (i, j)},
    )
    return L, rec


def generate():
    (X, A), _ = setup()
    P = {(i, j): Pair(X[i], X[j]) for i, j in product(V, repeat=2)}
    W, H = balanced(X, A)
    branches = []
    U = {}
    for i, j in edges:
        y, s = edge(X, A, P, H, i, j)
        branches.append(s)
        U[i, j] = y
    lam = []
    Y = []
    gauges = {}
    for v in V:
        D = P[v, v]
        z = arrcomb(
            [W[2].get((v, v), empty)] + [t[2][v, v] for k, t in U.items() if v in k],
            [1] + [-1] * sum(v in k for k in U),
        )
        assert not deriv(X[v], X[v], z)
        if v == 1:
            assert not vec(z)
            continue
        # z = inner change + shift
        L = solve(D.d0.row_join(D.one([A[v, v]])), D.one([z]))
        G = comb(D.c0, L[:-1, 0])
        lam.append(Q(L[-1, 0]))
        Y.append([int(v in k) for k in edges])
        gauges[v] = writemat(G)
        for p in IJ:
            assert z[p] == add(dact(X[v].b[p], X[v].b[p], G), scale(lam[-1], A[v, v][p]))
    incidence = sp.Matrix(Y)
    assert incidence.rank() == 4
    t = solve(incidence, sp.Matrix(lam))
    return dict(
        graph="K(2,3)",
        branches=branches,
        check_order=7,
        whole_degree=max(W),
        whole={k: digest(v) for k, v in W.items()},
        whole_second={k: writearr(W[2].get((k, k), empty)) for k in V},
        edge_order=edges,
        incidence=Y,
        loop_differences=list(map(str, lam)),
        edge_shift=list(map(str, t)),
        gauge=gauges,
        derivative=dict(gauge="1+h N/3", reverse="-4/9", parameter="-9 x^2/4"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/five.json", generate(), opt.save)
