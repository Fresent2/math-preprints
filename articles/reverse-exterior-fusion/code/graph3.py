"""Exact reconstruction of all occupancy blocks, and lower nonliftable examples."""

from wedge import *
from math import prod as intprod
from functools import cache


def obstructions():
    report = []
    for n, raw in [
        (6, [(12, 34, 1), (13, 24, -1), (14, 23, 1)]),
        (9, [(12, 45, 1), (13, 46, 1), (23, 47, 1)]),
    ]:
        E = edges(n, 3)
        F = edges(n - 2, 2)
        p = lambda a: (a // 10 - 1, a % 10 - 1)
        addr = lambda a, j: E.index((j,) + tuple(t + 2 for t in p(a)))
        M = {(F.index(p(a)), F.index(p(b))): s for a, b, s in raw}
        K = {(addr(a, 0), addr(b, 1)): s for a, b, s in raw}
        J = {(0, 1): 1}
        assert sym_mat(len(E), K).rank() == 3
        assert not re(len(F), bulk(n - 2), [M])
        assert not mixed(n, 1, 3, [J], [K]) and not mixed(n, 3, 1, [K], [J])
        assert not mixed(n, 3, 3, [K], [K])
        S1 = set(a for a, b, c in raw)
        S2 = set(b for a, b, c in raw)
        dims = [len(set("".join(map(str, S)))) for S in (S1, S2)]
        assert dims == ([4, 3] if n == 6 else [3, 4])
        report.append(
            dict(
                n=n,
                r=1,
                k=3,
                d=len(E),
                nonzero=[[i, j, c] for (i, j), c in K.items()],
                quotient_ordered_pairs=raw,
                quotient_support_dims=dims,
                rank=3,
                lower_self=True,
                seed_both_orders=True,
                self=True,
                obstruction=(
                    "rank bound 2 for a singular exterior output in dimension 4"
                    if n == 6
                    else "different support dimensions and plane space without a common factor"
                ),
            )
        )
    return report


def wedge_map(m, h):
    """Right wedge: exterior h tensor V -> exterior h+1."""
    M = {}
    E = edges(m, h + 1)
    for i, t in enumerate(edges(m, h)):
        for b in range(m):
            if b not in t:
                w = t + (b,)
                M[E.index(tuple(sorted(w))), i * m + b] = sign(w)
    return M


def normalized_fusion(n, k, xi, H):
    if not k:
        return lambda x: {(0, 0): Fraction(1)}
    W = fusion(n, k, {0: xi}, {0: H})
    c = (-1) ** (k * (k - 1) // 2) * factorial(k) * 2**k
    assert W and all(e == 0 for i, e in W)

    def ev(x):
        g = c * intprod(x + i + j - k for i in range(k) for j in range(i + 1, k))
        return scale(Fraction(1, g), plus(*(scale(x**i, T) for (i, e), T in W.items())))

    # Verify the spectral gcd convention, including the degree bound used for interpolation.
    X = s.Symbol("x")
    d = s.Poly(c * s.prod(X + i + j - k for i in range(k) for j in range(i + 1, k)), X)
    for ij in set().union(*(A.keys() for A in W.values())):
        t = s.Poly(sum(A.get(ij, 0) * X**i for (i, e), A in W.items()), X)
        f, g = t.div(d)
        assert g.is_zero and f.degree() <= k
    return ev


def graphcase(m, c, D, xi):
    n = m + 2
    L = plus({(0, 1): 1}, scale(c, {(1, 0): 1}))
    H = plus(L, {(i + 2, j + 2): z for (i, j), z in D.items()})
    assert mul(H, H) == scale(c, ident(n))
    lower = [normalized_fusion(m, h, xi, D) for h in range(m + 1)]
    report = []
    for k in range(1, n + 1):
        top = normalized_fusion(n, k, xi, H)
        E = edges(n, k)

        def idx(b):
            return [i for i, t in enumerate(E) if sum(e < 2 for e in t) == b]

        def place(b, T):
            B = idx(b)
            return {(B[i], B[j]): t for (i, j), t in T.items()}

        # k+1 distinct interpolation points for polynomials of degree at most k.
        for x in range(9, 10 + k):
            u = Fraction(x, 2)
            I = ident(m)
            V = {}
            if k <= m + 1:
                P = lower[k - 1](x + 1)
                Z = ident(comb(m, k - 1))
                U = plus(scale(xi, Z), scale(Fraction(-1, 2), lie(m, D, k - 1)))
                W = plus(kron(ident(2), mul(U, P), len(Z)), scale(u, kron(L, P, len(Z))))
                V.update(place(1, W))
                if k <= m:
                    A = wedge_map(m, k - 1)
                    M = plus(kron(U, I, m), scale(u, kron(Z, D, m)))
                    W = mul(A, mul(M, mul(kron(P, I, m), tr(A))))
                    V.update(place(0, scale(Fraction(1, k), W)))
                if k >= 2:
                    S = ident(comb(m, k - 2))
                    A = wedge_map(m, k - 2)
                    U = plus(scale(xi, S), scale(Fraction(-1, 2), lie(m, D, k - 2)))
                    M = plus(kron(U, I, m), scale(-u - Fraction(1, 2), kron(S, D, m)))
                    B = mul(M, mul(tr(A), mul(P, A)))
                    W = {
                        (i, j): z
                        for i in range(len(S))
                        for j in range(len(S))
                        if (z := sum(B.get((i * m + a, j * m + a), 0) for a in range(m)))
                    }
                    V.update(place(2, scale(Fraction(1, m - k + 2), W)))
            else:
                V = scale(xi**2 - c * (u + Fraction(n - 1, 2)) ** 2, lower[m](x))
            assert top(x) == V, (n, k, c, x, plus(top(x), scale(-1, V)))
            val = lower[m](x)[0, 0] * lower[m](-x)[0, 0]
            assert val == intprod(xi**2 - c * (u + Fraction(m - 1, 2) - j) ** 2 for j in range(m))
        report.append(
            dict(
                k=k,
                degree_at_most=k,
                interpolation_points=k + 1,
                pair_slots=[len(idx(j)) for j in range(3)],
            )
        )
    return dict(N=n, c=c, xi=xi, D=[[a, b, v] for (a, b), v in D.items()], checks=report)


def graphchecks():
    return [
        graphcase(1, 1, {(0, 0): -1}, 3),
        graphcase(2, 1, {(0, 0): 1, (0, 1): 3, (1, 1): -1}, 2),
        graphcase(3, 0, {(0, 1): 1}, 2),
    ]
