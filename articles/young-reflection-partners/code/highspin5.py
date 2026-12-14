"""Full reflection residuals on irreducible sl(2) modules.
One calculation uses total-spin projectors. The other uses Young tensor words.
All matrix products and weights use integer or rational entries."""

from fusion5 import *
from smith3 import youngboundary
from wedge import matrix_coeff, norm
from bounded5 import full_id, deformation


def conv(p, q):
    v = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            v[i + j] += a * b
    return v


def spin_bulk(m):
    d = m + 1
    I = ident(d * d)
    H = {(i, i): m - 2 * i for i in range(d) if m != 2 * i}
    E = {(i - 1, i): i for i in range(1, d)}
    F = {(i + 1, i): m - i for i in range(m)}
    X = plus(kron(H, H, d), scale(2, kron(E, F, d)), scale(2, kron(F, E, d)))
    c = [m * m - 2 * j * (2 * m - j + 1) for j in range(m + 1)]
    R = [{} for _ in range(m + 1)]
    for j, t in enumerate(c):
        V = I
        den = 1
        for s in c:
            if s == t:
                continue
            V = mul(V, plus(X, scale(-s, I)))
            den *= t - s
        assert mul(flip(d), V) == scale((-1) ** j, V)
        assert sym_mat(d * d, V).rank() == 2 * (m - j) + 1
        w = [1]
        for i in range(m):
            w = conv(w, [i - m if i < j else m - i, 1])
        for a, s in enumerate(w):
            R[a] = plus(R[a], scale(Fr(s, den), V))
    assert R[-1] == I
    assert R[0] == scale(factorial(m), flip(d))
    return norm(R), E


def nilpoly(m):
    N = [{} for i in range(m + 1)]
    W = [1]
    for j in range(m + 1):
        # E^j/j! on the monomial basis
        C = {(i - j, i): comb(i, j) for i in range(j, m + 1)}
        for i, z in enumerate(W):
            N[i] = plus(N[i], scale(z, C))
        W = conv(W, [-j, 2])
    return N


def diagpoly(m, p):
    K = [{} for i in range(m + 1)]
    for j in range(m + 1):
        g = [1]
        for i in range(m):
            g = conv(g, [p - i, -1 if i < j else 1])
        for i, z in enumerate(g):
            if z:
                K[i][j, j] = z
    return K


def word_match(m, R, E, K, N):
    lam = (m,)
    D = model(2, lam)
    d = D["dim"]
    c = Fr(m - 1, 2)
    W = {(i, i): comb(m, i) for i in range(d)}
    Z = {(i, i): Fr(1, comb(m, i)) for i in range(d)}
    assert mul(W, mul(D["A"][0, 1], Z)) == E
    A = kron(W, W, d)
    B = kron(Z, Z, d)
    X = primitive_poly(higher(2, lam, ident(d * d)))[0]
    G = primitive_poly(higher(2, lam, ident(d * d), True))[0]
    assert equal([mul(A, mul(t, B)) for t in X], R)
    assert equal([mul(A, mul(t, B)) for t in G], subst(R, m - 1))
    for xi, H, L in [(1, {(0, 1): 2}, N), (m + 1 - c, {(0, 0): 1, (1, 1): -1}, K)]:
        _, U = youngboundary(2, lam, {0: xi}, {0: H})
        Q = primitive_poly(matrix_coeff(U))[0]
        assert equal([mul(W, mul(t, Z)) for t in Q], subst(L, c))
    return True


def testspin(m):
    R, E = spin_bulk(m)
    d = m + 1
    N = nilpoly(m)
    K = diagpoly(m, m + 1)
    J = {(0, m): 1}
    counts = [full_id(R, L, d) for L in (K, N, [J])]
    neg = []
    for j in range(1, m + 1):
        P = {(i - j, i): factorial(i) // factorial(i - j) for i in range(j, m + 1)}
        if j == 1:
            assert all(deformation(R, P, d, u) is None for u in range(1, 2 * m + 3))
        else:
            neg.append(deformation(R, P, d, 2 * m + 1))
            assert neg[-1]
    result = dict(
        m=m,
        spin=str(Fr(m, 2)),
        centred=True,
        dimension=d,
        full_positive_cases=3,
        interpolation_points=counts,
        bad_infinitesimals=neg,
        young_words=word_match(m, R, E, K, N) if m <= 5 else None,
    )
    return result


def all_spins():
    return [testspin(m) for m in range(1, 8)]
