"""Independent exact substitution in (z-w)RTT and unrestricted splitting.
All fractions are over Q. A rational block is stored as t^2 N(t)/D(t), t=1/z.
The scalar correction returning to the chosen determinant is specified in the text.
"""

from eval6 import *


def independent_split(S, T, candidates, forced=()):
    # Unknown H is an arbitrary dim(S)-by-dim(T) matrix. Kill unequal weights
    # by diagonal equations, then impose ALL root equations on its entries.
    wtS, wtT = S.weights(), T.weights()
    coords = [(a, b) for a in range(S.d) for b in range(T.d) if wtS[a] == wtT[b]]
    eqs = defaultdict(dict)
    for i, j in S.g:
        if i == j:
            continue
        A = rows_dict(tr(S.g[i, j]))
        D = rows_dict(T.g[i, j])
        for r, (c, d) in enumerate(coords):
            for a, x in A[c].items():
                addto(eqs[i, j, a, d], r, x)
            for b, x in D[d].items():
                addto(eqs[i, j, c, b], r, -x)
    ns, _, _ = elim(eqs.values(), len(coords))
    H = [{coords[j]: x for j, x in w.items()} for w in ns]
    cob = [asvec(inter(S.b, T.b, x)) for x in H]
    C = [asvec(y) for y in candidates]
    d0 = len(elim(cob, 0)[1])
    d = len(elim(cob + C, 0)[1])
    assert d == d0 + len(C)
    for W in forced:
        v = asvec(W)
        assert len(elim(cob + [v], 0)[1]) == d0 + 1
        assert len(elim(cob + C + [v], 0)[1]) == d
    return dict(
        variables=S.d * T.d,
        equal_weight=len(coords),
        g_hom=len(ns),
        cob=d0,
        augmented=d,
        forced_nonsplit=len(forced),
    )


def serial(X):
    return {f"{i},{j}": vect(v) for (i, j), v in sorted(X.items()) if v}


def compact(block):
    d, M = block
    return dict(denominator=d, numerator_starting_at_two=list(map(serial, M)))


def unit(n, d):
    return {(i, j): ident(d) if i == j else {} for i, j in product(range(n), repeat=2)}


def smul(p, b):
    return [
        sum(a * c for i, a in enumerate(p) for j, c in enumerate(b) if i + j == k)
        for k in range(len(p) + len(b) - 1)
    ]


def mmul(p, B):
    return [
        gsum(
            [X for j, X in enumerate(B) if 0 <= k - j < len(p)],
            [p[k - j] for j, X in enumerate(B) if 0 <= k - j < len(p)],
        )
        for k in range(len(p) + len(B) - 1)
    ]


def times(c, M):
    return scalar(M, c)


def translate(S):
    """Derivative of L(z-a) at a=0, scalar-adjusted in order 2."""
    s = S.s
    gamma = Fr(sum(S.weights()[0]), S.n)
    I = unit(S.n, S.d)
    return [1, -2 * s, s * s], [
        sm(S.g, times(-gamma, I)),
        sm(times(-2 * s - gamma, S.g), times(2, S.b), times(2 * s * gamma, I)),
        sm(times(s * s + 2 * s * gamma, S.g), times(-s - gamma, S.b), times(-s * s * gamma, I)),
        sm(times(-s * s * gamma, S.g), times(s * gamma, S.b)),
    ]


def check(S, T, block, paths=()):
    """paths is a list of (coefficient,U,V), meaning t^2/(1-st) times U,V.
    Substitute literal matrix products over the common denominator. Independent
    from highest-root reduction, the propagation of modes and the rank bound."""
    assert S.s == T.s and S.n == T.n
    n = S.n
    s = S.s
    H = [1, -s]
    D, N = block
    assert D[0] == 1
    assert not plus(*(N[0][i, i] for i in range(n)))
    O = {k: {} for k in S.g}
    # If (1-st) divides D, avoid a redundant common factor.
    e = [1]
    for c in D[1:]:
        e.append(c + s * e[-1])
    if e[-1] * s == 0:
        if s:
            e.pop()
        h = [1]
    else:
        e = D
        h = H

    def diagonal(A):
        return mmul(e, [unit(n, A.d), sm(A.g, times(-s, unit(n, A.d))), sm(A.b, times(-s, A.g))])

    U = diagonal(S)
    V = diagonal(T)
    Y = [O, O] + mmul(h, N)
    w = [0, 0] + e
    length = max(map(len, [U, V, Y, w]))

    def series(p, ij, X):
        return X[p][ij] if p < len(X) else {}

    w = w + [0] * (length + 1 - len(w))

    def cross(i, j, k, l):
        u = plus(*(scale(c, mul(A[i, j], B[k, l])) for c, A, B in paths))
        return [
            [
                plus(
                    mul(series(a, (i, j), U), series(b, (k, l), Y)),
                    mul(series(a, (i, j), Y), series(b, (k, l), V)),
                    scale(w[a] * w[b], u),
                )
                for b in range(length + 1)
            ]
            for a in range(length + 1)
        ]

    tested = 0
    for i, j, k, l in product(range(n), repeat=4):
        A = cross(i, j, k, l)
        B = cross(k, l, i, j)
        C = cross(i, l, k, j)
        for a, b in product(range(length), repeat=2):
            z = plus(
                A[a + 1][b],
                scale(-1, B[b][a + 1]),
                scale(-1, A[a][b + 1]),
                B[b + 1][a],
                C[a][b],
                scale(-1, C[b][a]),
            )
            if z:
                v = min(z)
                raise AssertionError(("RTT", S.name, T.name, a, b, i, j, k, l, v, z[v]))
            tested += S.d * T.d
    return tested


def simple(S, X):
    return [1, -S.s], [X]


def lifted(M, E, F, C, D, v):
    from ext6 import krylov, matcombine

    K, z = krylov(F, D * v)
    seq = [matcombine(M + E, C * t) for t in K.columnspace()]
    deg = len(seq)
    den = [1] + [-nz(Fr(z[deg - i])) for i in range(1, deg + 1)]
    return den, [gsum(seq[: k + 1], den[k::-1]) for k in range(deg)]
