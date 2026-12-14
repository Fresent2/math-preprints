"""Bigraded Tor formula for the five-simple Serre category. Independent path and
Euler checks. Keys (q,k,h) record extension degree, nonloop steps, loop steps."""

import argparse
from collections import Counter
from functools import cache
from itertools import product
from math import comb

import sympy as sp
from bar import Graph
from certificate import store_or_compare
from contraction import V, basis, multiply, sigma, terms

O = 1


def classcheck(level):
    # Enumerate all equivalence classes by adjoining one letter to shorter classes.
    G = Graph()
    small = [(a, b) for k in (2, 3) for a, b in G.classes(k).items() if a != b]
    D = {(0, i): [(i,)] for i in V}
    R = {}
    out = []
    for n in range(1, level + 1):
        words = [(j, *w) for j in V for i in G.neigh[j] for w in D[n - 1, i]]
        tab = {w: w for w in words}

        def root(w):
            while w != tab[w]:
                tab[w] = tab[tab[w]]
                w = tab[w]
            return w

        for a, b in small:
            m = n - len(a) + 1
            if m < 0:
                continue
            for t in D[m, a[-1]]:

                def attach(h):
                    u = t
                    for v in h[-2:0:-1]:
                        u = R[len(u)][v, *u]
                    return root((h[0], *u))

                x, y = attach(a), attach(b)
                if x != y:
                    tab[max(x, y)] = min(x, y)
        R[n] = {w: root(w) for w in words}
        for i in V:
            D[n, i] = [w for w in words if w[0] == i and R[n][w] == w]
        matrix = []
        for i in V:
            c = Counter((sum(a != b for a, b in zip(w, w[1:])), w[-1]) for w in D[n, i])
            for j in V:
                for k in range(n + 1):
                    assert c[k, j] == (len(basis(i, j, k)) if k else int(i == j != O))
            matrix.append([sum(c[k, j] for k in range(n + 1)) for j in V])
        out.append(dict(n=n, dimension=sum(map(sum, matrix)), matrix=matrix))
    return out


def unit():
    return Counter({(0, 0, 0): 1})


def shift(D, m=0, b=0):
    return Counter({(q + m, k, h + b): v for (q, k, h), v in D.items()})


def times(X, Y, N):
    T = Counter()
    for (q, k, h), a in X.items():
        for (r, l, g), b in Y.items():
            if k + l + h + g <= N:
                T[q + r, k + l, h + g] += a * b
    return T


def add(X, Y):
    T = X.copy()
    T.update(Y)
    return T


def cut(X, N):
    return Counter({(q, k, h): v for (q, k, h), v in X.items() if v and k + h <= N})


def base(N):
    data = {(a, b): Counter() for a, b in product(V, repeat=2)}
    for j in V:
        for q in range(1, N + 1):
            for i, k in terms(j, q):
                if k <= N:
                    data[i, j][q, k, 0] += 1
    return data


@cache
def rank_cut(i, j, q, k):
    """Through O. Reduce left powers of the period using duality.
    The only potentially two-dimensional target components occur for the hubs."""
    ranks = []
    for r in range(1, q):
        s = q - r
        a, b = (r - 1) // 7, (s - 1) // 7
        v = sigma(j) if (a + b) % 2 else j
        rr, ss = r - 7 * a, s - 7 * b
        for p, (m, d) in enumerate(terms(v, rr)):
            if m != O:
                continue
            for e, (u, t) in enumerate(terms(O, ss)):
                if u == i and k == t + d + 12 * (a + b):
                    X = multiply(v, rr, p, ss, e)
                    if any(X):
                        ranks.append((rr, ss, X))
    assert not ranks or all(z[2] == ranks[0][2] or z[2] == [-c for c in ranks[0][2]] for z in ranks)
    return int(bool(ranks))


def tor(N):
    C = base(N)
    F = {}
    marks = Counter({(0, 0, h): 1 for h in range(1, N + 1)})
    R = add(unit(), marks)
    M = times(C[O, O], marks, N)
    W = unit()
    X = M
    while X:
        W.update(X)
        X = times(X, M, N)
    L = times(W, marks, N)
    for i, j in product(V, repeat=2):
        T = C[i, j] + times(times(C[i, O], L, N), C[O, j], N)
        if i == j == O:
            F[i, j] = times(T, R, N) + unit()
        elif O in (i, j):
            F[i, j] = T
        else:
            if i == j:
                T += unit()
            K = Counter({(q, k, h): v - rank_cut(i, j, q, k) for (q, k, h), v in C[i, j].items()})
            if i == j:
                K += unit()
            assert all(v >= 0 for v in K.values())
            U = T.copy()
            U.subtract(shift(T, b=1))
            U.update(shift(K, b=1))
            U.update(shift(K, 1, 1))
            F[i, j] = cut(U, N)
        assert all(c > 0 and q <= h + k for (q, k, h), c in F[i, j].items())
    return F


def euler(F, N):
    E = {}
    for a, b in product(V, repeat=2):
        D = Counter()
        for (q, k, h), v in F[a, b].items():
            D[k, h] += v * (-1) ** q
        E[a, b] = {z: x for z, x in D.items() if x}
    P = {}
    for a, b in product(V, repeat=2):
        P[a, b] = [
            (k, h, len(basis(a, b, k)))
            for k in range(N + 1)
            for h in range(N - k + 1)
            if basis(a, b, k) and (k or not h or a != O)
        ]
    for a, b in product(V, repeat=2):
        C = Counter()
        for p in V:
            for (k, h), v in E[a, p].items():
                for s, t, w in P[p, b]:
                    if k + h + s + t <= N:
                        C[k + s, h + t] += w * v
        assert {k: v for k, v in C.items() if v} == ({(0, 0): 1} if a == b else {})


def tensor_rank(r, h):
    # Coefficient matrix of the ideal generated by all neighboring differences
    # multiplied together. Dual relations restrict one adjacent pair to its diagonal.
    def tup(r, d):
        if d < 0:
            return
        if r == 1:
            yield (d,)
        else:
            for k in range(d + 1):
                for v in tup(r - 1, d - k):
                    yield (k, *v)

    strings = list(tup(r, h))
    rows = {s: i for i, s in enumerate(strings)}
    N = len(rows)
    V0 = []
    for y in tup(r, h - r + 1):
        col = sp.zeros(N, 1)
        for u in product((0, 1), repeat=r - 1):
            z = list(y)
            for i, b in enumerate(u):
                z[i + b] += 1
            col[rows[tuple(z)]] += (-1) ** u.count(0)
        V0.append(col)
    targets = {}
    for n, s in enumerate(strings):
        for j in range(r - 1):
            q = (j, s[:j], s[j] + s[j + 1], s[j + 2 :])
            if q not in targets:
                targets[q] = sp.zeros(N, 1)
            targets[q][n] = 1
    M = sp.Matrix.hstack(*V0) if V0 else sp.zeros(N, 0)
    R = sp.Matrix.hstack(*targets.values()) if targets else sp.zeros(N, 0)
    k = comb(h, r - 1)
    assert (M.T * R).is_zero_matrix and M.to_DM().rank() == k and R.to_DM().rank() == N - k
    return [r, h, N, k]


def run(N):
    F = tor(N)
    euler(F, N)
    low = []
    for q in range(5):
        Z = [[sum(c for (t, _, h), c in F[i, j].items() if t == q) for j in V] for i in V]
        low.append(Z)
    for h in range(N - 3):
        assert F[O, O][3, 4, h] == 1
    return dict(
        through_total=N,
        coefficients={f"{i},{j}": [[*d, v] for d, v in sorted(F[i, j].items())] for i, j in F},
        triples="q=Ext degree, k=nonloop length, h=loop length, multiplicity",
        truncated_totals=low,
        path_checks=classcheck(14),
        diagonal_ideal_checks=[tensor_rank(r, h) for r in range(1, 5) for h in range(7)],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--cutoff", type=int, default=22)
    opt = ap.parse_args()
    if opt.cutoff == 22:
        store_or_compare("data/graded.json", run(22), opt.save)
    else:
        import json

        if opt.save:
            ap.error("only the default bound is part of the certificate")
        print(json.dumps(run(opt.cutoff)))
