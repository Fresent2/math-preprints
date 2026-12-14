"""One exterior boundary site; all matrices over integers in x=2u.
Functions receive the direct RE, product and fused-word routines of run.py.
"""

from wedge import *


def compact(n, r, shift4=None):
    m = n - 1
    d = comb(m, r)
    I = ident(n * d)
    J = kron(ident(m), ident(d), d)
    Q = kron({(m, m): 1}, ident(d), d)
    A = plus(*(kron({(i, j): 1}, lie(m, {(j, i): 1}, r), d) for i in range(m) for j in range(m)))
    assert mul(A, A) == plus(scale(1 - r, A), scale(r, J))
    B = n - 2 if shift4 is None else shift4
    # 16*(u-b-1)*(u-b+r), times the q-normalized solution
    K = [
        scale((B + 4) * (B - 4 * r), I),
        plus(scale(2 * (-B - 4 - B + 4 * r), I), scale(4 * (B + 4 - 4 * r), J), scale(-16, A)),
        scale(4, plus(Q, scale(-1, J))),
    ]
    assert K[1] == plus(
        scale(-16, A), scale(2 * (4 - 4 * r), J), scale(2 * (-2 * B - 4 + 4 * r), Q)
    )
    return K, d


def restriction(n, r, K, d, tau):
    m = n - 1
    g = comb(n, r)
    X = plus(*(kron({(i, j): 1}, lie(n, {(j, i): 1}, r), g) for i in range(n) for j in range(n)))
    I = ident(n * g)
    B = n - 2
    idx = [edges(n, r).index(z) for z in edges(m, r)]
    E = kron(ident(n), {(i, j): 1 for j, i in enumerate(idx)}, g, d)

    def evaluate(T):
        P = prod(
            {(1, 0): scale(2, I), (0, 0): plus(scale(T, I), scale(4, X))},
            {(1, 0): scale(2, kron(tau(n), ident(g), g)), (0, 0): scale(-B, I)},
            {(1, 0): scale(2, I), (0, 0): plus(scale(4 * r - 4 - T, I), scale(4, X))},
            {(0, 0): E},
        )
        return matrix_coeff(P)

    DD = evaluate(4 * r - 4 - B)
    reducedK = [mul(tr(E), C) for C in DD]
    assert all(mul(E, Z) == T for T, Z in zip(DD, reducedK))
    assert reducedK == [plus(scale(B, X), scale(2, Y)) for X, Y in zip(K + [{}], [{}] + K)]
    bad = evaluate(4 * r - 4 - B + 1)
    assert any(mul(E, mul(tr(E), C)) != C for C in bad)
    return True


def one_site(n, r, k, shared, fuse, tau):
    K, d = compact(n, r)
    m = n - 1
    assert not shared(n, d, K)
    restriction(n, r, K, d, tau)
    B = edges(m, r)
    H = edges(n, k)
    C = comb(n, k)
    a = tuple(range(r))
    delta = tuple(range(r, 2 * r))
    ia = B.index(a)
    jd = B.index(delta)
    J = {(i, r + i): 1 for i in a}

    def value(W, i, j, d):
        return {(p // d, q // d): x for (p, q), x in W.items() if (p % d, q % d) == (i, j)}

    def one_change(X):
        total = []
        for j in a:
            E = a[:j] + (r + j,) + a[j + 1 :]
            total.append(scale(sign(E), value(X, B.index(tuple(sorted(E))), ia, d)))
        return plus(*total)

    assert [one_change(M) for M in K] == [{}, scale(-16, J), {}]
    doub = [value(M, jd, ia, d) for M in K]
    assert bool(any(doub)) == (r == 1)
    Z = fuse(n, d, k, K, ia)
    P = [{(i // d, j): c for (i, j), c in M.items() if i % d == jd} for M in Z]
    for j in range(len(P) - 1, -1, -1):
        if P[j]:
            break
    if not any(P):
        assert k < r or k > n - r
        return dict(n=n, r=r, k=k, dimension=d, zero=True)
    assert r <= k <= n - r
    P = P[: j + 1]
    h = k - r
    Q = edges(n - 2 * r, h)
    rows = [H.index(a + tuple(i + 2 * r for i in z)) for z in Q]
    cols = [H.index(delta + tuple(i + 2 * r for i in z)) for z in Q]
    e0 = {(rows[i], cols[i]): 1 for i, z in enumerate(Q) if n - 2 * r - 1 not in z}
    e1 = {(rows[i], cols[i]): 1 for i, z in enumerate(Q) if n - 2 * r - 1 in z}
    v = 2 * (h - 1) - (n - 2 - 4 * r)
    U = [plus(scale(2 * r - v, e0), scale(-2 * r - v, e1)), plus(scale(2, e0), scale(-2, e1))]
    actual, g = primitive(P)
    if not U[1]:
        U.pop()
    TT = primitive(U)[0]
    assert TT == actual or TT == [scale(-1, M) for M in actual]
    assert not mixed(n, k, k, actual, actual)
    assert not mixed(n, k, 1, actual, [J]) and not mixed(n, 1, k, [J], actual)
    # Leading physical normalization, including sign from exterior tau on output.
    # Each boundary has leading 4*x^2, inner crossings x and unnormalized wedge k!
    top = 2 * k + k * (k - 1) // 2
    assert j == top - r
    out_tau = plus(scale((-1) ** k, e0), scale((-1) ** (k - 1), e1))
    leading = scale(4**k * factorial(k) * 4**r * factorial(r), out_tau)
    assert P[-1] == leading, (n, r, k, P[-1], leading)
    # Direct colour sum of the r freely exchanged Wilson propagators.
    O = plus(*(kron(lie(n, {(i, q): 1}, k), lie(m, {(q, i): 1}, r), d) for i in a for q in delta))
    term = ident(C * d)
    for p in range(r):
        assert not value(term, jd, ia, d)
        term = mul(O, term)
    converted = value(term, jd, ia, d)
    assert converted == scale(factorial(r) ** 2, plus(e0, e1))
    return dict(
        n=n,
        r=r,
        k=k,
        dimension=d,
        shared=n * n * d,
        rank=len(Q),
        fused_degree=top,
        first_hbar=r,
        coefficient_over_tau=2**r * factorial(r),
        direct_colour_sum=factorial(r) ** 2,
        common=g,
        coefficients=[[[i, j, z] for (i, j), z in sorted(U.items())] for U in actual],
        seed=True,
        self_equation=True,
        restriction=True,
    )


def run_single(shared, fuse, tau):
    return [
        one_site(*z, shared, fuse, tau)
        for z in [(3, 1, 2), (5, 2, 1), (5, 2, 2), (5, 2, 3), (7, 2, 3), (7, 3, 3)]
    ]
