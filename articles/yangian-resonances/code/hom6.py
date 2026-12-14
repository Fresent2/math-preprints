"""Full two-evaluation intertwiners and adapted Smith bases, over Q."""

from eval6 import *
from fusion5 import subst


def hom(n, lam, mu):
    M, A, D, C = product_module(n, lam, mu, 0)
    W, B, E, F = product_module(n, lam, mu, 0, True)
    assert A == B and D == E and M.g == W.g
    H = highest_copies(M, M)
    m = len(H)
    matrix = defaultdict(dict)
    for i, U in enumerate(H):
        assert not asvec(inter(M.g, M.g, U))
        for j, (Y, Z) in enumerate([(F, C), (D, D)]):
            for q, t in asvec(inter(Y, Z, U)).items():
                matrix[q][i + m * j] = t
    ids = elim(matrix.values(), 0)[1]
    rows = list(matrix.values())
    keys = list(matrix)
    x = sp.Symbol("s")
    L = sp.Matrix(
        len(ids), m, lambda i, j: rows[ids[i]].get(j, 0) + x * rows[ids[i]].get(m + j, 0)
    )
    assert L.rank() == m - 1
    monics = []
    minors = []
    g = None

    def minor_at(a):
        Y = L.subs(x, a)
        cols = list(Y.rref()[1])
        rs = list(Y.T.rref()[1])
        assert len(cols) == len(rs) == m - 1
        minor = sp.Poly(L[rs, cols].det(method="domain-ge"), x, domain=sp.QQ)
        assert minor.eval(a) != 0
        minors.append(
            dict(
                rows=[keys[ids[i]] for i in rs],
                columns=cols,
                value=str(sp.factor(minor.as_expr())),
            )
        )
        monics.append(minor)
        return minor.monic()

    g = minor_at(0)
    if g.degree() > 0:
        roots = sp.roots(g, x)
        assert sum(roots.values()) == g.degree()
        for a in roots:
            if g.eval(a) == 0:
                g = g.gcd(minor_at(a))
    assert g.degree() == 0
    return dict(
        n=n,
        lam=lam,
        mu=mu,
        d=M.d,
        unknowns=M.d**2,
        centralizer=m,
        nontrivial_rows=len(rows),
        compressed_rows=len(ids),
        minors=minors,
        determinantal_divisor=str(g.as_expr()),
        basis_hash=hsh(H),
    )


def sparse(A):
    return {k: nz(Fr(t)) for k, t in A.todok().items() if t}


def smith(s, Z):
    """Lift source columns and read the reciprocal action on the target.
    Source basis E ordered bottom to head. Target Y=F(t) X(t) t^{-e}.
    Recover the extension blocks independently from the opposite action."""
    M, ix, B, G, E, L, edges = Z
    F, Grev = adj_R()
    F = subst(F, s)
    f = F[0]
    # exponent two columns via the first-order correction from G(t).
    exps = [
        (2 if abs(s) == 1 else 1) if i in ix[0] else 0 if i in ix[-1] else 1 for i in range(64)
    ]
    corr = {}
    if abs(s) == 1:
        # Recover a first jet of lifts for all of Im G(0).
        U = product_module(3, (2, 1), (2, 1), s)[0]
        H = highest_copies(U, U)
        g0, g1 = subst(Grev, s)[:2]
        bot = {(i, j): t for (i, j), t in E.items() if j in ix[0]}
        A = [mul(g0, mul(h, bot)) for h in H]
        rows = defaultdict(dict)
        for j, C in enumerate(A + [bot]):
            for k, t in C.items():
                rows[k][j] = t
        ns = elim(rows.values(), len(H) + 1)[0]
        x = next(v for v in ns if v.get(len(H)))
        sec = plus(*(scale(nz(Fr(-x.get(j, 0), x[len(H)])), U0) for j, U0 in enumerate(H)))
        assert mul(g0, mul(sec, bot)) == bot
        corr = mul(g1, mul(sec, bot))
    Y = uniprod(F, [E, corr])
    rows = [{} for _ in range(3)]
    for p, W in enumerate(Y):
        for (i, j), z in W.items():
            assert p >= exps[j]
            if p - exps[j] < 3:
                rows[p - exps[j]][i, j] = z
    J = inv(rows[0], 64)
    assert mul(J, rows[0]) == ident(64)
    M0, A, D, _ = product_module(3, (2, 1), (2, 1), s, True)
    norms = defaultdict(int)
    # Polynomial identity for the Yangian intertwiner on the whole line.
    orig = product_module(3, (2, 1), (2, 1), s)[0]
    for ij in B:
        assert uniprod([M0.b[ij], D[ij]], F) == uniprod(F, [orig.b[ij], D[ij]])
        assert mul(J, mul(M0.g[ij], rows[0])) == G[ij]
        H = uniprod([M0.b[ij], D[ij]], rows)
        JH = []
        for p in range(3):
            Hc = plus(H[p], *(scale(-1, mul(rows[k], JH[p - k])) for k in range(1, p + 1)))
            JH.append(mul(J, Hc))
        for i, j in product(range(64), repeat=2):
            deg = exps[i] - exps[j]
            if deg < 0:
                assert not B[ij].get((i, j), 0)
            else:
                assert all(not JH[k].get((i, j), 0) for k in range(deg))
                z = JH[deg].get((i, j), 0)
                assert z == B[ij].get((i, j), 0)
                if z:
                    norms[deg] += 1
    return dict(
        exponents=dict(Counter(exps)),
        source_basis=hsh(E),
        correction=vect(corr),
        target_basis=hsh(rows[0]),
        recovered_nonzero_B_entries_by_order=dict(norms),
    )


def counterexample(n=2):
    """Same primitive forward and reverse polynomials on two different lattices.
    Check the actions and integral blocks over Q(t)."""
    t = sp.Symbol("t")
    M, A, D, X = product_module(n, (1,), (1,), 0)
    XP = product_module(n, (1,), (1,), 0, True)[3]
    d = n * n
    I = sp.eye(d)
    P = sym_mat(d, flip(n))
    E = (I + P) / 2
    H = (I - P) / 2

    def cv(m):
        return sym_mat(d, m)

    def ratio(r):
        return (1 + t**r) / (1 - t**r)

    def f(W):
        return W.applyfunc(sp.cancel)

    def acts(r, dual):
        Y = XP if dual else X
        return {k: f(cv(Y[k]) + ratio(r) * cv(D[k])) for k in D}

    F = E + t * H
    G = t * E + H
    U = F
    V = E + H / t
    assert f(V * (E + t**3 * H) * V - F) == sp.zeros(d)
    assert f(U * (t**3 * E + H) * U - t * t * G) == sp.zeros(d)
    Y = acts(1, False)
    Z = acts(1, True)
    pairs = [
        (Y, Z),
        (
            {k: f(U * v * V) for k, v in acts(3, False).items()},
            {k: f(V * v * U) for k, v in acts(3, True).items()},
        ),
    ]
    out = []
    for a, b in pairs:
        counts = [0] * 4
        for k in D:
            assert f(F * a[k] - b[k] * F) == sp.zeros(d)
            assert f(G * b[k] - a[k] * G) == sp.zeros(d)
            for j, T in enumerate([a, b]):
                W = T[k].subs(t, 0)
                assert not W.has(sp.zoo, sp.nan)
                for K in (E, H):
                    assert K * W * K == K * Y[k].subs(t, 0) * K
                counts[2 * j] += len((E * W * H).todok())
                counts[2 * j + 1] += len((H * W * E).todok())
        out.append(counts)
    a, b = out
    assert a[0] == a[3] == 0 and a[1] > 0 and a[2] > 0 and b == [0] * 4
    return dict(
        n=n,
        primitive_maps=["E+tH", "tE+H"],
        special_offblock_counts=out,
        denominators=["1-t", "1-t^3"],
        removed_reverse_order=2,
    )
