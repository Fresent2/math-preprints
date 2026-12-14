"""Nonprincipal reflection nesting, using independent exact matrix products.
The last tensor slot is the common quantum space. All power series use x=1/u.
"""

from wedge import *
from gauss import comm, cut
from math import comb


def diag(n, p):
    return {(i, n - p + i): 1 for i in range(p)}


def mult(a, b, d):
    return [plus(*(mul(a[i], b[k - i]) for i in range(k + 1))) for k in range(d + 1)]


def add(a, b):
    return [plus(u, v) for u, v in zip(a, b)]


def neg(a):
    return [scale(-1, u) for u in a]


def inv(a, n, d):
    assert a[0] == ident(n)
    h = [ident(n)]
    for j in range(1, d + 1):
        h.append(neg([plus(*(mul(a[k], h[j - k]) for k in range(1, j + 1)))])[0])
    assert mult(a, h, d) == mult(h, a, d) == [ident(n)] + [{}] * d
    return h


def sub(a, I, J, b):
    r = {z: i for i, z in enumerate(I)}
    c = {z: i for i, z in enumerate(J)}
    return [
        {
            (b * r[i // b] + i % b, b * c[j // b] + j % b): x
            for (i, j), x in A.items()
            if i // b in r and j // b in c
        }
        for A in a
    ]


def reduceblock(T, n, p, b, d):
    U = list(range(p))
    V = list(range(n - p, n))
    Q = list(range(p, n - p))
    B = sub(T, U, V, b)
    Y = sub(T, Q, V, b)
    Z = sub(T, U, Q, b)
    D = add(sub(T, Q, Q, b), neg(mult(mult(Y, inv(B, p * b, d), d), Z, d)))
    assert not Y[0] and not Z[0] and D[0] == sub(T[:1], Q, Q, b)[0]
    return B, D, Y, Z


def translate(A, offset):
    # u -> u+offset
    return [A[0]] + [
        plus(*(scale(comb(k - 1, j - 1) * (-offset) ** (k - j), A[j]) for j in range(1, k + 1)))
        for k in range(1, len(A))
    ]


def reflection(T, n, b, is_rtt=False):
    # componentwise in u^{-1},v^{-1}; both powers <= precision
    d = len(T) - 1

    def get(i, j):
        return [cut(X, i, j, b) for X in T]

    M = {(i, j): get(i, j) for i in range(n) for j in range(n)}
    from itertools import product

    def z(k, l, s, t):
        if s < 0 or t < 0:
            return {}
        return cut(mul(T[s], T[t]), k, l, b)

    def r(i, j, k, l, s, t):
        if s < 0 or t < 0:
            return {}
        return mul(M[i, j][s], M[k, l][t])

    def c(i, j, k, l, s, t):
        return plus(r(i, j, k, l, s, t), scale(-1, r(k, l, i, j, t, s)))

    def p(i, j, k, l, s, t):
        return plus(r(k, j, i, l, s, t), scale(-1, r(k, j, i, l, t, s)))

    def q(i, j, k, l, s, t):
        return plus(z(i, l, s, t) if j == k else {}, scale(-1, z(k, j, t, s)) if i == l else {})

    # Use direct convolution, including the last double-flip contraction.
    nonzero = 0
    for i, j, k, l in product(range(n), repeat=4):
        f = i, j, k, l
        for s, t in product(range(d + 1), repeat=2):
            e = c(*f, s, t - 2)
            nonzero += int(bool(e))
            R = plus(e, scale(-1, c(*f, s - 2, t)), p(*f, s - 1, t - 2), p(*f, s - 2, t - 1))
            if not is_rtt:
                R = plus(
                    R,
                    q(*f, s - 1, t - 2),
                    scale(-1, q(*f, s - 2, t - 1)),
                    z(k, l, s - 2, t - 2) if i == j else {},
                    scale(-1, z(k, l, t - 2, s - 2)) if i == j else {},
                )
            if R:
                return dict(component=f, order=(s, t), value=R[min(R)])
    return nonzero


def test(n, p, d=7):
    b = n
    m = n - 2 * p
    G = kron(diag(n, p), ident(b), b)
    U = ident(n * b)
    P = flip(n)
    L = plus(P, scale(-3, U))
    R = plus(P, scale(3, U))
    W = prod({(0, 0): U, (1, 0): L}, {(0, 0): G, (1, 0): scale(7, U)}, {(0, 0): U, (1, 0): R})
    T = [W.get((k, 0), {}) for k in range(d + 1)]
    B, D, Y, Z = reduceblock(T, n, p, b, d)
    assert not D[0]
    E = D[1:]
    assert E[0] == scale(7, ident(m * b))
    for A in B:
        for i in range(p):
            for j in range(p):
                L0 = kron(ident(m), cut(A, i, j, b), b)
                for H in E:
                    assert not comm(L0, H)
    # The scalar product is the same before removing the common power.
    for k in range(d + 1):
        z = plus(*(scale((-1) ** j, mul(T[k - j], T[j])) for j in range(k + 1))).get((0, 0), 0)
        assert plus(*(scale((-1) ** j, mul(D[k - j], D[j])) for j in range(k + 1))) == scale(
            z, ident(m * b)
        )
    if p == 1:
        # Independent two-site quantum minor at u-1,u, after the sum scalar.
        def diaglift(A):
            return [kron(ident(m), t, b) for t in A]

        Q = add(
            mult(
                diaglift(translate(B, -1)),
                sub(T, list(range(1, n - 1)), list(range(1, n - 1)), b),
                d,
            ),
            neg(mult(translate(Y, -1), Z, d)),
        )
        assert Q == mult(diaglift(translate(B, -1)), D, d)
        assert Q != mult(diaglift(translate(B, 1)), D, d)
    else:
        T0 = T
        # Eliminate p pairs from the outside in; use the correct paired labels.
        labels = list(range(n))
        for i in range(p):
            j = labels.index(n - p + i)
            perm = list(range(0, j)) + list(range(j + 1, len(labels))) + [j]
            T0 = sub(T0, perm, perm, b)
            _, T0, _, _ = reduceblock(T0, len(labels), 1, b, d)
            labels = [labels[u] for u in perm[1:-1]]
            assert T0[0] == kron(diag(len(labels), p - i - 1), ident(b), b)
        assert T0 == D
    nb = reflection(B, p, b, True)
    nd = reflection(E, m, b)
    assert isinstance(nb, int) and isinstance(nd, int) and nd
    wrong = reflection(translate(E, 1), m, b)
    assert isinstance(wrong, dict)
    return dict(
        n=n,
        p=p,
        residual_dimension=m,
        boundary=b,
        extracted_through=d,
        RTT_commutators=nb,
        RE_commutators=nd,
        bad_translation=wrong,
        pivot_mode="minor" if p == 1 else "successive",
        commute=True,
        product=True,
    )


def all_pivots():
    return [test(*t) for t in [(4, 1), (5, 1), (6, 2)]]
