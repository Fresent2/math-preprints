"""Gauss commutators for nonzero central product, in two-site evaluation modules."""

from gauss import *
import sympy as s
from pivot7 import mult, add, neg, inv, sub, diag


def check(n, r, d=6):
    m = n - 2 * r
    b = n * n
    U = ident(n * b)
    J = kron(diag(n, r), ident(b), b)
    P = transposition(n, 3, 0, 1)
    Q = transposition(n, 3, 0, 2)

    def L(z, M):
        return {(0, 0): U, (1, 0): plus(M, scale(-z, U))}

    T = prod(L(2, P), L(-3, Q), {(0, 0): J, (1, 0): scale(7, U)}, L(3, Q), L(-2, P))
    T = [T.get((j, 0), {}) for j in range(d + 1)]
    A = range(r)
    R = range(n - r, n)
    S = range(r, n - r)

    def blk(i, j):
        return sub(T, i, j, b)

    def mm(*terms):
        a = terms[0]
        for u in terms[1:]:
            a = mult(a, u, d)
        return a

    def bar(a):
        return [scale((-1) ** k, t) for k, t in enumerate(a)]

    B = blk(A, R)
    H = inv(B, r * b, d)
    X = mm(blk(R, R), H)
    Y = mm(blk(S, R), H)
    Z = mm(H, blk(A, S))
    D = add(blk(S, S), neg(mm(Y, B, Z)))
    z = mm(T, bar(T))
    assert all(M == scale(M.get((0, 0), 0), U) for M in z)
    z = [M.get((0, 0), 0) for M in z]
    assert z[2] == -49
    if m:
        assert D[1] == scale(7, ident(m * b))
    delta = plus(
        scale(2, plus(*(cut(B[2], j, j, b) for j in range(r)))),
        scale(-1, plus(*(cut(mul(B[1], B[1]), j, j, b) for j in range(r)))),
        scale(r, plus(*(cut(B[1], j, j, b) for j in range(r)))),
    )
    holes = add(mm(bar(Z), D, bar(Y)), mm([scale(t, ident(r * b)) for t in z], bar(H)))
    assert add(blk(R, A), neg(mm(X, blk(A, A)))) == holes

    def check0(i, j):
        E = kron({(j, i): 1}, ident(b), b)
        M = kron(ident(r), cut(X[1], i, j, b), b)
        V = add(mm(X, [E] + [{}] * d, X), mm(holes, [E] + [{}] * d, H))
        assert all(comm(M, T) == S for T, S in zip(X, V))
        return sum(bool(t) for t in V)

    verified = sum(check0(i, j) for i in range(r) for j in range(r))
    for j in range(1, d):
        assert comm(kron(ident(r), delta, b), X[j]) == plus(
            scale(4, X[j + 1]), scale(-2, mul(Z[1], Y[j]))
        )
        for i in range(m):
            for a in range(r):
                y = cut(Y[1], i, a, b)
                E = kron({(a, i): 1}, ident(b), b)
                assert comm(kron(ident(r), y, b), X[j]) == plus(
                    *(mul(mul(X[l], E), Y[j - l]) for l in range(1, j))
                )
    ys = [cut(y, i, j, b) for y in Y for i in range(m) for j in range(r)]
    M = s.SparseMatrix.vstack(*(sym_mat(b, a) for a in ys)) if ys else s.zeros(b, b)
    K = s.Matrix.hstack(*M.nullspace())
    q = K.cols
    assert q > 0

    def restriction(A):
        cols = K.T.rref()[1]
        C = K.extract(cols, range(q)).inv() * (sym_mat(b, A) * K).extract(cols, range(q))
        assert K * C == sym_mat(b, A) * K
        return C

    C = restriction(delta)
    for X0 in B:
        for i in range(r):
            for j in range(r):
                restriction(cut(X0, i, j, b))
    for i in range(r):
        moments = [restriction(cut(t, i, i, b)) for t in X]
        for j in range(1, d):
            A = moments[j]
            assert C * A - A * C == 4 * moments[j + 1]
        L, N = moments[1:3]
        assert L * N - N * L == L**2 + z[2] * s.eye(q)
        assert (L**2).trace() == -q * z[2]
        assert L * N - N * L != L**2
    return dict(
        n=n,
        p=r,
        b=b,
        order=d,
        z=z,
        preserved_common_kernel=q,
        projected_square_trace=49 * q,
        xx_nonzero=verified,
    )


def jordan():
    records = []
    for sizes in [(2, 1), (4, 3, 1), (4, 3, 3, 2, 1), (7, 6, 5, 5, 2, 2, 1)]:
        d = sum(sizes)
        N = s.zeros(d)
        H = s.zeros(d)
        J = s.zeros(d)
        t = 0
        for idx, r in enumerate(sizes):
            for j in range(r):
                H[t + j, t + j] = r - j - 1
            for j in range(1, r):
                N[t + j - 1, t + j] = 1
            if idx and sizes[idx - 1] == r + 1:
                for j in range(r):
                    J[t + j, t - r - 1 + j] = r - j
            t += r
        assert H * N - N * H == N
        # Build all tested C by projecting to the kernel of ad_N^2.
        A = N * J - J * N
        assert N * A - A * N == s.zeros(d)
        C = J - (H**2 + H) / 2
        R = C * N - N * C
        assert N * R - R * N == N**2 and R**d == s.zeros(d)
        records.append(dict(blocks=sizes, rank=R.rank(), extra=bool(J != s.zeros(d))))
    return records


def test_delay():
    return dict(evaluation=[check(*a) for a in [(2, 1), (3, 1), (4, 2), (5, 2)]], jordan=jordan())
