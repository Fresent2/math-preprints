"""Higher ambient symmetric-power tests, using the word model and a
separate trace-Casimir spectral product. Variables in centred coordinates."""

from highspin5 import *
from bounded5 import residual_slice
from math import comb, factorial


def row_bulk(D):
    m = D["k"]
    b = D["dim"]
    I = ident(b * b)
    O = plus(*(kron(M, D["A"][j, i], b) for (i, j), M in D["A"].items()))
    cs = [m * m - j * (2 * m - j + 1) for j in range(m + 1)]
    R = [{} for _ in range(m + 1)]
    for l, c in enumerate(cs):
        P = I
        den = 1
        for x in cs:
            if x == c:
                continue
            P = mul(P, plus(O, scale(-x, I)))
            den *= c - x
        assert mul(P, P) == scale(den, P)
        assert mul(P, flip(b)) == scale((-1) ** l, P)
        assert sum(z for (a, t), z in P.items() if a == t) == den * weyl(D["n"], (2 * m - l, l))
        w = [1]
        for i in range(m):
            w = conv(w, [i - m if i < l else m - i, 1])
        for j, z in enumerate(w):
            R[j] = plus(R[j], scale(Fr(z, den), P))
    assert R[-1] == I
    return norm(R)


def large_row(n, m, r):
    D = model(n, (m,))
    d = D["dim"]
    U = ident(d * d)
    H = {(i, i + r): 1 for i in range(r)}
    L = {(i, i): (-1 if r <= i < 2 * r else 1) for i in range(n)}
    E = plus(*(D["A"][k] for k in H))
    R = row_bulk(D)
    R0 = primitive_poly(higher(n, (m,), U))[0]
    G0 = primitive_poly(higher(n, (m,), U, True))[0]
    assert equal(R, R0) and equal(subst(R, m - 1), G0)
    row_diag = diagpoly(m, m + 1)
    val = [sum(r <= j < 2 * r for j in a) for a in D["keys"]]
    diagonal = [{(i, i): M[j, j] for i, j in enumerate(val) if (j, j) in M} for M in row_diag]
    nil = [{} for _ in range(m + 1)]
    P = ident(d)
    w = [1]
    for j in range(m + 1):
        assert all(z % factorial(j) == 0 for z in P.values())
        F = {k: int(z // factorial(j)) for k, z in P.items()}
        for t, c0 in enumerate(w):
            nil[t] = plus(nil[t], scale(c0, F))
        w = conv(w, [-j, 2])
        P = mul(P, E)
    assert not P
    sing = [F]
    c = Fr(m - 1, 2)
    assert sym_mat(d, F).rank() == comb(m + r - 1, m)
    records = []
    for xi, A, K in [(m + 1 - c, L, diagonal), (1, scale(2, H), nil), (0, H, sing)]:
        _, word = youngboundary(n, (m,), {0: xi} if xi else {}, {0: A})
        W = primitive_poly(matrix_coeff(word))[0]
        assert equal(W, subst(K, c))
        points = full_id(R, K, d)
        records.append(dict(degree=len(K) - 1, raw_matches=True, points=points))
    # Degenerating a nontrivial E^j term before j=m gives a negative test.
    fail = residual_slice(R, [E], [E], d, 2 * m + 1)
    assert fail
    t = min(fail)
    i = min(fail[t])
    return dict(
        N=n,
        m=m,
        r=r,
        ambient=d,
        deficient_rank=comb(m + r - 1, m),
        solution_checks=records,
        wrong_power=[2 * m + 1, t, i, fail[t][i]],
    )


def nonbinary_cases():
    return [large_row(*x) for x in [(3, 2, 1), (4, 2, 2), (3, 3, 1), (4, 3, 2)]]
