"""Orbifold boundary contractions and exact ordered Yangian tests.
Use x=2z/hbar, B=4b, T=4t. Every tensor entry is an integer.
Normalize by scalar polynomials only after verifying the unreduced words.
"""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

from wedge import *
import json, centres


def put(M, n, b, d, j):
    """M: V x B -> V x B on site j of d vector lines, shared boundary B."""
    out = {}
    for (i, k), v in M.items():
        x, a = divmod(i, b)
        y, c = divmod(k, b)
        for q in range(n ** (d - 1)):
            pre, post = divmod(q, n ** (d - j - 1))
            ix = lambda p, t: ((pre * n + p) * n ** (d - j - 1) + post) * b + t
            out[ix(x, a), ix(y, c)] = v
    return out


def shared(n, b, K):
    x = shift([kron(scale(2, flip(n)), ident(b), b), ident(n * n * b)], -1)
    y = shift([kron(scale(2, flip(n)), ident(b), b), ident(n * n * b)])
    A = {(i, 0): put(M, n, b, 2, 0) for i, M in enumerate(K) if M}
    B = {(0, i): put(M, n, b, 2, 1) for i, M in enumerate(K) if M}
    return polyplus(prod(x, A, y, B), pscale(-1, prod(B, y, A, x)))


def tau(n):
    return {(i, i): 1 if i == n - 1 else -1 for i in range(n)}


def dress(n, T, old=None):
    B = n - 2
    if old is None:
        old = [scale(-B, ident(n)), scale(2, tau(n))]
    b = 1 + max(i for i, j in old[-1])  # dimension all old legs
    b //= n

    def crossing(t):
        return {
            (0, 0): kron(plus(scale(t, ident(n * n)), scale(4, flip(n))), ident(b), b),
            (1, 0): scale(2, ident(n * n * b)),
        }

    return matrix_coeff(
        prod(crossing(T), {(i, 0): put(M, n, b, 2, 0) for i, M in enumerate(old)}, crossing(-T)), 0
    )


def block(K, b, i, j):
    return [
        {(a // b, c // b): v for (a, c), v in m.items() if (a % b, c % b) == (i, j)} for m in K
    ]


def compress(K, n):
    return [
        {
            (a // n * (n - 1) + a % n, c // n * (n - 1) + c % n): v
            for (a, c), v in m.items()
            if max(a % n, c % n) < n - 1
        }
        for m in K
    ]


def fuse(n, b, k, K, source=None):
    E = kron(embedding(n, k), ident(b), b)
    W = {
        (0, 0): E
        if source is None
        else {(a, c // b): v for (a, c), v in E.items() if c % b == source}
    }
    for j in range(k - 1, -1, -1):
        f = shift(K, 0, 2 * j + 1 - k)
        W = prod({q: put(M, n, b, k, j) for q, M in f.items()}, W)
        for i in range(j - 1, -1, -1):
            p = plus(scale(i + j + 1 - k, ident(n**k)), transposition(n, k, i, j))
            W = prod({(1, 0): ident(n**k * b), (0, 0): kron(p, ident(b), b)}, W)
    return matrix_coeff(prod({(0, 0): tr(E)}, W), 0)


def verifyTransition(n, r, k):
    T = [-n + 2, 7, -3][:r]
    K = None
    for t in reversed(T):
        K = dress(n, t, K)
    b = n**r
    a = sum(i * n ** (r - 1 - i) for i in range(r))
    v = sum((r + i) * n ** (r - 1 - i) for i in range(r))
    W = fuse(n, b, k, K, a)
    sub = [{(i // b, j): z for (i, j), z in M.items() if i % b == v} for M in W]
    if k < r or k > n - r:
        assert not any(sub)
        return dict(N=n, r=r, k=k, shifts_4t=T, zero=True)
    H = k - r
    m = n - 2 * r
    U = edges(n, k)
    Q = edges(m, H)
    # Predicted primitive ratio from the strictly smaller seed. Constants
    # do not depend on the line shifts. Compare even when a branch is absent.
    rows = [U.index(tuple(range(r)) + tuple(j + 2 * r for j in w)) for w in Q]
    cols = [U.index(tuple(range(r, 2 * r)) + tuple(j + 2 * r for j in w)) for w in Q]
    e0 = {(rows[i], cols[i]): 1 for i, w in enumerate(Q) if m - 1 not in w}
    e1 = {(rows[i], cols[i]): 1 for i, w in enumerate(Q) if m - 1 in w}
    delta = 2 * (H - 1) - (n - 2 - 4 * r)
    T0 = [
        plus(scale(2 * r - delta, e0), scale(-2 * r - delta, e1)),
        plus(scale(2, e0), scale(-2, e1)),
    ]
    # For zero-dimensional residual ambient space use the constant branch.
    while not sub[-1]:
        sub.pop()
    A, g = primitive(sub)
    N0, _ = primitive(T0)
    assert A == N0 or A == [scale(-1, M) for M in N0], (n, r, k, A, N0, g)
    err = re(comb(n, k), RR(n, k, k), A)
    assert not err
    wrong = None
    if e0 and e1:
        wrong = re(comb(n, k), RR(n, k, k), [plus(T0[0], T0[1]), T0[1]])
        if delta:
            assert wrong
    return dict(
        N=n,
        r=r,
        k=k,
        shifts_4t=T,
        word_dimension=n ** (k + r),
        rank=len(Q),
        entries=[[[i, j, z] for (i, j), z in sorted(M.items())] for M in A],
        gcd=g,
        wrong=witness(wrong),
        self_equation=True,
    )


def vector(n):
    m = n - 1
    B = n - 2
    full = dress(n, -B)
    assert not shared(n, n, full)
    assert not any(block(full, n, n - 1, 0))
    out = block(full, n, 0, n - 1)
    assert any(out)
    assert not any(block(dress(n, B), n, 0, n - 1))
    t = dress(n, 0)
    assert any(block(t, n, n - 1, 0))
    K = compress(full, n)
    F = {(i * m + j, j * m + i): 1 for i in range(m) for j in range(m)}
    Q = kron({(m, m): 1}, ident(m), m)
    S = [
        scale(B * B - 16, ident(n * m)),
        plus(scale(-16, F), scale(-4 * B, Q)),
        scale(4, kron(tau(n), ident(m), m)),
    ]
    assert all(A == plus(scale(B, X), scale(2, Y)) for A, X, Y in zip(K, S + [{}], [{}] + S))
    assert not shared(n, m, S)
    # Ward residual against every gl(U) generator with trace compensation.
    for a in range(m):
        for c in range(m):
            X = plus(
                kron(plus({(a, c): 1}, {(m, m): -1} if a == c else {}), ident(m), m),
                kron(ident(n), {(a, c): 1}, m),
            )
            assert all(mul(X, M) == mul(M, X) for M in S)
    U = prod(
        {(i, 0): M for i, M in enumerate(S)},
        {(i, 0): scale((-1) ** i, M) for i, M in enumerate(S)},
    )
    assert all(M == scale(M[0, 0], ident(n * m)) for M in U.values())
    J = {(0, 1): 1}
    assert block(S, m, 1, 0) == [{}, scale(-16, J), {}]
    assert not re(n, RR(n, 1, 1), [J])
    # K_phys = tau + h/z [-b I -9 tau/(4n) -2F]; truncate after h.
    # With x=2z/h: keep 2n times x K_phys. Degree 4-d in x,y equals h^d.
    L = [
        plus(scale(-n * B, ident(n * m)), scale(-9, kron(tau(n), ident(m), m)), scale(-8 * n, F)),
        scale(2 * n, kron(tau(n), ident(m), m)),
    ]
    order3 = shared(n, m, L)
    assert all(i + j < 2 for i, j in order3)
    # The full graph answer in the transported variable, stripped on the right.
    # x=2u. L[0]=4n (A0+2C) tau. Clear 8n^2 x^2.
    tree = kron(tau(n), ident(m), m)
    coeff = mul(L[0], tree)
    assert mul(tree, L[0]) == coeff
    L2 = [mul(coeff, L[0]), scale(4 * n, L[0]), scale(8 * n * n, tree)]
    residual = shared(n, m, L2)
    assert residual and all(i + j <= 2 for i, j in residual)
    # At 45 degrees, keeping z instead of w adds (N/8) to the first-order shift.
    wrong = shared(n, m, [plus(L2[0], scale(n * n, L[0]))] + L2[1:])
    shifted = {k: v for k, v in wrong.items() if sum(k) == 3}
    assert shifted
    # Distort the off-diagonal to destroy the order-2 reflection identity.
    broken = shared(n, m, [plus(L[0], scale(n, F)), L[1]])
    bad = {k: v for k, v in broken.items() if sum(k) == 2}
    assert bad
    naive = plus(kron(J, {(0, 0): 1, (1, 1): -1}, 2), kron(ident(n), {(1, 0): 1, (0, 1): 1}, 2))
    assert mul(naive, naive) == ident(2 * n)
    fail = shared(n, 2, [naive])
    assert fail
    return dict(
        N=n,
        dimension=n * n * m,
        ward_generators=m * m,
        truncated_residual_h_orders=sorted(set(4 - i - j for i, j in order3)),
        two_exchange_residual_h_orders=sorted(set(6 - i - j for i, j in residual)),
        untransported_h3=witness(shifted),
        disturbed_h2=witness(bad),
        reverse_leak=[[[i, j, z] for (i, j), z in A.items()] for A in out],
        unitary_numerator={str(i): M[0, 0] for (i, _), M in sorted(U.items())},
        naive=witness(fail),
    )


if __name__ == "__main__":
    import two4, loop4
    from jets4 import run_jets
    from single4 import run_single
    from cayley4 import run_cayley

    print(
        json.dumps(
            dict(
                second_order=two4.go(),
                image_loop=loop4.check(),
                cayley_models=run_cayley(shared, fuse),
                positive_jets=run_jets(),
                single_site=run_single(shared, fuse, tau),
                scalar_checks=[centres.scalars(n) for n in (3, 5, 7)],
                vector=[vector(n) for n in (3, 5, 7)],
                transitions=[
                    verifyTransition(*a)
                    for a in [
                        (3, 1, 2),
                        (5, 1, 2),
                        (5, 1, 3),
                        (5, 2, 1),
                        (5, 2, 2),
                        (5, 2, 3),
                        (7, 2, 2),
                        (7, 2, 3),
                    ]
                ],
            ),
            indent=2,
        )
    )
