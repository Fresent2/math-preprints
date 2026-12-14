"""Exact typed Young crossings. Work on columns to avoid giant tensor matrices."""

from young import *
from functools import cache
from wedge import primitive, transposition


def mul_const(A, B):
    return [mul(A, mul(X, B[1])) for X in B[0]]


def scale_all(K, c):
    return [scale(c, M) for M in K]


def prim(L):
    L = L.copy()
    while L and not L[-1]:
        L.pop()
    if not L:
        return [], "0"
    return primitive(L)


def at(C, i, k, n, d):
    out = {}
    z = n ** (k - 1 - i)
    for (p, q), t in C.items():
        r, a = divmod(p, d)
        s, b = divmod(q, d)
        for h in range(n ** (k - 1)):
            pre, post = divmod(h, z)
            idx = lambda j, x: ((pre * n + j) * z + post) * d + x
            out[idx(r, a), idx(s, b)] = t
    return out


def uniprod(P, Q):
    out = [{} for _ in range(len(P) + len(Q) - 1)]
    for i, M in enumerate(P):
        for j, A in enumerate(Q):
            if M and A:
                out[i + j] = plus(out[i + j], mul(M, A))
    return out


def reduced(L):
    den = lcm(*(y.denominator for M in L for y in M.values()))
    return [{a: int(t * den) for a, t in M.items() if t} for M in L], den


def primitive_poly(L):
    return prim(reduced(L)[0])


def equal(P, Q):
    if P == Q:
        return True
    if len(P) != len(Q):
        return False
    if not Q:
        return False
    a = next(iter(Q[-1]))
    if a not in P[-1]:
        return False
    return scale_all(P, Q[-1][a]) == scale_all(Q, P[-1][a])


def sub(P, d):
    return [M for (i, j), M in sorted(shift(P, 0, d).items())]


def subst(P, d=0, l=1):
    dic = shift(P, 0, d)
    return [scale(l**i, dic.get((i, 0), {})) for i in range(len(P))]


def wordR(n, lam, opposite=False, detail=False):
    """Unbraided R_{V,F} as a product of all constituent crossings."""
    D = model(n, lam)
    k = D["k"]
    d = D["dim"]
    Id = ident(n ** (k + 1))
    X = kron(ident(n), D["E"], n**k, d)
    Y = kron(ident(n), D["L"], d, n**k)
    A = [X]
    for j in reversed(range(k)) if opposite else range(k):
        Q = transposition(n, k + 1, 0, j + 1)
        A = uniprod([plus(Q, scale((1 if opposite else -1) * D["cs"][j], Id)), Id], A)
    W = [mul(Y, S) for S in A]
    assert all(mul(X, T) == S for T, S in zip(W, A))
    I = ident(n * d)
    C = Cmat(D)
    if opposite:
        # product equals prod_{j=2}^k(x+c_j)*(x+C)
        H = [C, I]
        for c in D["cs"][1:]:
            H = uniprod([{(i, i): c for i in range(n * d)}, I], H)
        assert H == W
    else:
        A = uniprod([scale(-1, C), I], W)
        assert all(M == scale(M.get((0, 0), 0), I) for M in A)
        z = sp.Symbol("z")
        P = sum(M.get((0, 0), 0) * z**i for i, M in enumerate(A))
        assert sp.rem(P, sp.prod(z - c for c in addable(n, lam)), z) == 0
    p, g = primitive_poly(W)
    assert len(p) == (2 if opposite else len(addable(n, lam)))
    if detail:
        return p, g, W
    return p


def higher(n, lam, proj, opposite=False):
    """Full constituent product restricted on any input columns in F x F.
    The inner group of k swaps is computed by wordR. Clear one scalar
    gcd per constituent group and multiply the resulting polynomials.
    """
    D = model(n, lam)
    k = D["k"]
    d = D["dim"]
    e = kron(D["E"], ident(d), d)
    l = kron(D["L"], ident(d), d)
    A, den = reduced([mul(e, proj)])
    R = wordR(n, lam, opposite)
    for j in reversed(range(k)):
        fac = subst(R, D["cs"][j])
        A = uniprod([at(M, j, k, n, d) for M in fac], A)
    H = [mul(l, M) for M in A]
    assert all(mul(e, X) == Y for X, Y in zip(H, A))
    return H


def high(n, lam):
    D = model(n, lam)
    d = D["dim"]
    G = D["A"]
    I = ident(d)
    gens = [plus(kron(G[i, i + 1], I, d), kron(I, G[i, i + 1], d)) for i in range(n - 1)]
    L, _, _ = elim([x for g in gens for x in rows_dict(g).values()], d * d)
    E = {(i, j): z for j, h in enumerate(L) for i, z in h.items()}

    def wt(i):
        a = D["keys"][i // d] + D["keys"][i % d]
        return tuple(a.count(j) for j in range(n))

    W = [wt(next(iter(M))) for M in L]
    assert sum(weyl(n, a) for a in W) == d * d
    return E, W


def regular(n, lam):
    D = model(n, lam)
    d = D["dim"]
    H, W = high(n, lam)
    A, g = primitive_poly(higher(n, lam, H))
    B, h = primitive_poly(higher(n, lam, H, True))
    P = flip(d)
    assert equal([A[0]], [mul(P, H)])
    assert equal([A[-1]], [H]) and equal([B[-1]], [H])
    # Permute highest input columns using left inverse
    M = sym_mat(d * d, H)[:, : len(W)]
    ids = list(M.T.rref()[1])
    inv = M[ids, :].inv()
    Y = M.copy()
    for j in range(d * d):
        Y[j, :] = M[(j % d) * d + j // d, :]
    p = (inv * Y[ids, :]).todok()
    assert mul(H, p) == mul(P, H)
    for X in B:
        assert mul(X, p) == mul(P, X)
    witness = next(
        (
            (i, next(iter(T.items())))
            for i, X in enumerate(A)
            if (T := plus(mul(X, p), scale(-1, mul(P, X))))
        ),
        None,
    )
    return dict(
        highest=len(W),
        weights=W,
        degree=[len(A) - 1, len(B) - 1],
        gcd_outer=[g, h],
        flip_violation=witness,
    )


def vector_boundary(n, lam, r):
    """B(v) for K_i=e I+(v+c_i)J, all coefficients before projection."""
    D = model(n, lam)
    k = D["k"]
    d = D["dim"]
    I = ident(n**k)
    A = {(0, 0): D["E"]}
    J = {(i, n - r + i): 1 for i in range(r)}
    for j in reversed(range(k)):
        L = at(J, j, k, n, 1)
        cj = D["cs"][j]
        A = prod({(1, 0): L, (0, 1): I, (0, 0): scale(cj, L)}, A)
        for i in reversed(range(j)):
            R = plus(scale(cj + D["cs"][i], I), transposition(n, k, i, j))
            A = prod({(1, 0): scale(2, I), (0, 0): R}, A)
    W = {t: mul(D["L"], M) for t, M in A.items()}
    assert all(mul(D["E"], W[t]) == M for t, M in A.items())
    h = min(j for i, j in W)
    s0 = max(i for i, j in W if j == h)
    K = [W.get((i, h), {}) for i in range(s0 + 1)]
    H, g = primitive_poly(K)
    return H, h, g


def mixed_check(n, lam, r, K):
    D = model(n, lam)
    d = D["dim"]
    X = shift(wordR(n, lam), -1)
    Y = shift(wordR(n, lam, True))
    J = {(0, 0): kron({(i, n - r + i): 1 for i in range(r)}, ident(d), d)}
    T = {(0, i): kron(ident(n), M, d) for i, M in enumerate(K)}
    return polyplus(prod(X, J, Y, T), pscale(-1, prod(T, Y, J, X)))


def res(R, G, A, B, d):
    X = shift(R, -1)
    Y = shift(G, 1)
    P = {(i, 0): kron(M, ident(d), d) for i, M in enumerate(A)}
    Q = {(0, i): kron(ident(d), M, d) for i, M in enumerate(B)}
    return polyplus(prod(X, P, Y, Q), pscale(-1, prod(Q, Y, P, X)))
