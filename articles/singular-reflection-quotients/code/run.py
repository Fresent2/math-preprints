"""Verify the operator-valued examples on a single shared boundary factor."""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

from wedge import *
import json, gauss, weyl7, atlas7, towers7, pivot7, delay7


def shared(d, b, R, K):
    # Each matrix entry acts last on b, and both auxiliary legs see that same b.
    def put(m, a):
        T = {}
        for (i, j), v in m.items():
            k, i0 = divmod(i, b)
            l, j0 = divmod(j, b)
            for t in range(d):
                p, q = (k * d + t, l * d + t) if a == 1 else (t * d + k, t * d + l)
                T[p * b + i0, q * b + j0] = v
        return T

    x = shift([kron(m, ident(b), b) for m in R], -1)
    y = shift([kron(m, ident(b), b) for m in R])
    A = {(i, 0): put(m, 1) for i, m in enumerate(K)}
    B = {(0, i): put(m, 2) for i, m in enumerate(K)}
    return polyplus(prod(x, A, y, B), pscale(-1, prod(B, y, A, x))), A, B


def rank(d, M):
    return sym_mat(d, M).rank()


def sample(N, r, k):
    n = N - 2 * r
    h = k - r
    d = comb(N, k)
    q = comb(n, h)
    # A=(h-1)/2+Omega, 2A has square (h+1)^2.
    I = ident(q * n)
    C = plus(*(kron(lie(n, {(a, b): 1}, h), {(b, a): 1}, n) for a in range(n) for b in range(n)))
    D = plus(scale(h - 1, I), scale(2, C))
    assert mul(D, D) == scale((h + 1) ** 2, I)
    U = edges(N, k)
    S = edges(n, h)

    def insert(m):
        row = [U.index(tuple(range(r)) + tuple(j + 2 * r for j in a)) for a in S]
        col = [U.index(tuple(range(r, 2 * r)) + tuple(j + 2 * r for j in a)) for a in S]
        return {(row[i // n] * n + i % n, col[j // n] * n + j % n): z for (i, j), z in m.items()}

    def sol(t):
        return [
            plus(scale(t * t + (h + 1) ** 2, I), scale(2 * t, D)),
            plus(scale(2 * t, I), scale(2, D)),
            I,
        ]

    K = [insert(m) for m in sol(r)]
    err, A, B = shared(d, n, RR(N, k, k), K)
    assert not err
    err, AA, BB = shared(q, n, RR(n, h, h), sol(0))
    assert not err
    wrong = [insert(m) for m in sol(r + 1)]
    failure = shared(d, n, RR(N, k, k), wrong)[0]
    assert failure
    # Unrestricted mixed RE on V x W x B for the fixed J.
    J = kron({(i, i + r): 1 for i in range(r)}, ident(d * n), d * n)
    R = [kron(t, ident(n), n) for t in RR(N, 1, k)]
    X, Y = shift(R, -1), shift(R, 1)
    T = {(0, i): kron(ident(N), m, d * n) for i, m in enumerate(K)}
    E = polyplus(prod(X, {(0, 0): J}, Y, T), pscale(-1, prod(T, Y, {(0, 0): J}, X)))
    assert not E
    # The commutant on the shared space, via all blocks of D.
    blocks = [gauss.cut(D, i, j, n) for i in range(q) for j in range(q)]
    i = next(i for i, m in enumerate(blocks) if m and tr(m) != m)
    a, b = divmod(i, q)
    X = blocks[i]
    Y = blocks[b * q + a]
    comm = gauss.comm(X, Y)
    assert comm
    equations = [
        sym_mat(n * n, plus(kron(m, ident(n), n), scale(-1, kron(ident(n), tr(m), n))))
        for m in blocks
    ]
    dim = n * n - s.SparseMatrix.vstack(*equations).rank()
    assert (
        dim == 1
        and s.Matrix.hstack(*(sym_mat(n, m).reshape(n * n, 1) for m in blocks)).rank() == n * n
    )
    p = h + 1
    ind = rank(d * n, pval(K, p - r))

    def product_at(x, y):
        m = plus(*(scale(x**i, w) for (i, j), w in AA.items()))
        n0 = plus(*(scale(y**j, w) for (i, j), w in BB.items()))
        return rank(q * q * n, mul(m, n0))

    pair = product_at(p, p)
    if h == 1:
        assert ind == n * (n + 1) // 2 and pair == n * ind
        assert product_at(p, -p) == n * n * (n - 1) // 2 - comb(n, 3)
    # Identify an explicitly forbidden output produced by full RTT dressing.
    L = plus(*(kron(lie(N, {(i, j): 1}, k), {(j, i): 1}, N) for i in range(N) for j in range(N)))
    T0 = {(i // n, j // n): 1 for (i, j) in K[-1]}
    T0b = kron(T0, ident(N), N)
    off = plus(mul(L, T0b), mul(T0b, L))
    rows = {i for i, j in T0}
    bad = [(i, j, v) for (i, j), v in off.items() if i // N not in rows]
    assert bad
    return dict(
        N=N,
        r=r,
        k=k,
        shared_dim=d * d * n,
        lower_dimension=q,
        lower_auxiliary_n=n,
        exact_full_residual=True,
        exact_mixed=True,
        wrong_shift=witness(failure),
        boundary_commutant=dim,
        commutator_blocks=[a, b],
        commutator_2A=[[i, j, v] for (i, j), v in comm.items()],
        generic_one=q * n,
        generic_pair=q * q * n,
        at_positive_endpoint=ind,
        rank_plus_pair=pair,
        dressing_support_violation=bad[0],
    )


def outer(n, r, k):
    q = comb(n, k)
    t = min(k, n - k)
    J = {(i, i + r): 1 for i in range(r)}
    D = lie(n, J, k)
    Z = ident(q)
    for _ in range(t):
        Z = mul(D, Z)
    assert not mul(D, Z) and rank(q, Z) == comb(r, t)
    assert not mixed(n, 1, k, [J], [Z])
    assert not mixed(n, k, k, [Z], [Z])
    # Noncommuting coefficients must violate the full shared-space equation.
    X = kron(Z, {(0, 1): 1}, 2)
    Y = kron(Z, {(1, 0): 1}, 2)
    fail = shared(q, 2, RR(n, k, k), [X, Y])[0]
    assert fail and not shared(q, 2, RR(n, k, k), [X, kron(Z, ident(2), 2)])[0]
    return dict(n=n, r=r, k=k, rank=rank(q, Z), noncommuting_failure=witness(fail))


def finite(n, p):
    W, S = atlas7.run(n, p)
    assert not shared(n, n, [flip(n), ident(n * n)], W)[0]
    return S


def test():
    return dict(
        delay=delay7.test_delay(),
        pivots=pivot7.all_pivots(),
        tower=towers7.all_towers(),
        outer=[outer(*a) for a in [(6, 2, 1), (6, 2, 5), (6, 3, 2), (6, 3, 4)]],
        oscillator=[
            weyl7.test(*v)
            for v in [
                (1, 2, "sign"),
                (1, 2, "nilpotent"),
                (1, 3, "scalar"),
                (2, 2, "sign"),
                (2, 3, "nilpotent"),
            ]
        ],
        finite=[finite(*v) for v in [(2, 1), (3, 1), (4, 1), (4, 2)]],
        shared=[sample(*case) for case in [(4, 1, 2), (5, 1, 2), (6, 1, 3), (6, 2, 3)]],
        Gauss=[gauss.test(n, r) for n, r in [(4, 1), (5, 2), (6, 2)]],
    )


if __name__ == "__main__":
    print(json.dumps(test(), indent=2))
