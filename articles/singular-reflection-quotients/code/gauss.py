"""An independent noncommutative test of the Gauss identities.
We dress a rank-r square-zero constant by two vector RTT evaluations,
and compute its coefficients on one shared space of size n**2.
"""

from wedge import transposition
from exterior import *


def comm(A, B):
    return plus(mul(A, B), scale(-1, mul(B, A)))


def cut(m, r, c, b):
    return {(i - r * b, j - c * b): v for (i, j), v in m.items() if i // b == r and j // b == c}


def test(n=5, r=2, start=5):
    assert n > 2 * r
    m = n - 2 * r
    b = n * n
    U = ident(n * b)
    J = kron({(i, n - r + i): 1 for i in range(r)}, ident(b), b)
    P = transposition(n, 3, 0, 1)
    Q = transposition(n, 3, 0, 2)

    def L(z, M):
        return {(0, 0): U, (1, 0): plus(M, scale(-z, U))}

    W = prod(L(2, P), L(-3, Q), {(0, 0): J}, L(3, Q), L(-2, P))
    seq = [W.get((j, 0), {}) for j in range(start + 1)]

    def block(h, k):
        return [
            {
                (i - h * b, j - k * b): v
                for (i, j), v in w.items()
                if h * b <= i < (h + (m if h == r else r)) * b
                and k * b <= j < (k + (m if k == r else r)) * b
            }
            for w in seq
        ]

    def mm(A, B):
        return [plus(*(mul(A[j], B[i - j]) for j in range(i + 1))) for i in range(start + 1)]

    A = block(0, 0)
    B = block(0, n - r)
    C = block(n - r, 0)
    D = block(n - r, n - r)
    inv = [ident(r * b)]
    for i in range(1, start + 1):
        inv.append(scale(-1, plus(*(mul(B[j], inv[i - j]) for j in range(1, i + 1)))))
    X = mm(D, inv)
    Y = mm(block(r, n - r), inv)
    Z = mm(inv, block(0, r))
    assert mm(X, B) == D and mm(Y, block(0, r)) == block(r, r)
    assert mm(X, A) == C
    trace = lambda M: plus(*(cut(M, i, i, b) for i in range(r)))
    delta = plus(scale(2, trace(B[2])), scale(-1, trace(mul(B[1], B[1]))), scale(r, trace(B[1])))
    checks = nonzero = 0

    def verify(l, rhs, name):
        nonlocal checks, nonzero
        checks += 1
        if l:
            nonzero += 1
        if l != rhs:
            err = plus(l, scale(-1, rhs))
            raise AssertionError((name, len(l), len(rhs), list(err.items())[:4]))

    for j in range(1, start):
        verify(
            plus(
                mul(kron(ident(m), delta, b), Y[j]), scale(-1, mul(Y[j], kron(ident(r), delta, b)))
            ),
            scale(2, Y[j + 1]),
            ("dY", j),
        )
        verify(
            plus(
                mul(kron(ident(r), delta, b), Z[j]), scale(-1, mul(Z[j], kron(ident(m), delta, b)))
            ),
            scale(-2, Z[j + 1]),
            ("dZ", j),
        )
        verify(
            comm(kron(ident(r), delta, b), X[j]),
            plus(scale(4, X[j + 1]), scale(-2, mul(Z[1], Y[j]))),
            ("dX", j),
        )
        for i in range(m):
            for a in range(r):
                z = cut(Z[1], a, i, b)
                y = cut(Y[1], i, a, b)
                E = kron({(a, i): 1}, ident(b), b)
                F = tr(E)

                def ad(L, T, p, q):
                    return plus(
                        mul(kron(ident(p), L, b), T), scale(-1, mul(T, kron(ident(q), L, b)))
                    )

                verify(ad(z, Y[j], m, r), scale(-1, mul(F, X[j])), ("ZY", i, a, j))
                verify(ad(z, X[j], r, r), {}, ("ZX", i, a, j))
                verify(
                    ad(y, X[j], r, r),
                    plus(*(mul(mul(X[l], E), Y[j - l]) for l in range(1, j))),
                    ("YX", i, a, j),
                )
        for i in range(r):
            for a in range(r):
                x = cut(X[1], i, a, b)
                E = kron({(a, i): 1}, ident(b), b)
                verify(
                    comm(kron(ident(r), x, b), X[j]),
                    plus(*(mul(mul(X[l], E), X[j - l]) for l in range(1, j))),
                    ("XX", i, a, j),
                )
    return dict(
        n=n, r=r, boundary=b, series_degree=start, identities=checks, nonzero_sides=nonzero
    )
