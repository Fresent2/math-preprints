"""Exact Young-word crossings, all fixed fibres in the tabulated models and self tests."""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")


from fibres import *
from cross5 import cross
from columns5 import run_columns
from highspin5 import all_spins
from symmetric5 import nonbinary_cases


def restrict(D, r, opt=False):
    n = D["n"]
    d = D["dim"]
    lam = D["lam"]
    H, L = extreme(D, r)
    m = len(H)

    def pct(X, Y):
        idx = [a * d + b for a in X for b in Y]
        E = Ecol(idx)
        A = higher(n, lam, E, opt)
        M = [mul(tr(E), Y) for Y in A]
        if not opt:
            assert all(mul(E, W) == T for W, T in zip(M, A))
        return primitive_poly(M)[0]

    return (pct(L, H), pct(H, L)) if opt else (pct(H, H), pct(L, L))


def mixed_residual(Rtop, Rlow, G12, G21, K, m):
    X0, X1 = shift(Rtop, -1), shift(Rlow, -1)
    Y0, Y1 = shift(G12), shift(G21)
    A = {(i, 0): kron(M, ident(m), m) for i, M in enumerate(K)}
    B = {(0, i): kron(ident(m), M, m) for i, M in enumerate(K)}
    return polyplus(prod(X0, A, Y0, B), pscale(-1, prod(B, Y1, A, X1)))


def selfcheck(n, lam, r, K):
    D = model(n, lam)
    d = D["dim"]
    H, L = extreme(D, r)
    m = len(H)
    A = [submat(M, H, L) for M in K]
    T0, T1 = restrict(D, r)
    G0, G1 = restrict(D, r, True)
    assert len(T0) == len(T1) and len(G0) == len(G1)
    # The same leading normalization on opposite extreme components is mandatory.
    assert T0[-1] == T1[-1] and G0[-1] == G1[-1]
    assert not mixed_residual(T0, T1, G0, G1, A, m)
    fail = None
    if r == 1 and m > 1:
        assert len(A) == 1
        S = A[0]
        Sin = sym_mat(m, S).inv().todok()
        U = kron(S, ident(m), m)
        Uinv = kron(Sin, ident(m), m)
        W = kron(ident(m), S, m)
        Winv = kron(ident(m), Sin, m)
        V = kron(S, S, m)
        Vinv = kron(Sin, Sin, m)
        assert [mul(V, mul(M, Vinv)) for M in T1] == T0
        Y = [mul(U, mul(M, Uinv)) for M in G0]
        assert [mul(W, mul(M, Winv)) for M in G1] == Y
        if m == 2:
            assert equal(T0, [flip(2), ident(4)]) and equal(Y, T0)
        if m == 3:
            assert equal(Y, subst(T0, 1))
        bad = [{(i, i): 1 + i for i in range(m)}]
        neg = res(T0, Y, bad, bad, m)
        assert neg
        full = mul(Ecol(H), mul(mul(bad[0], S), tr(Ecol(L))))
        assert not mixed_check(n, lam, r, [full])
        fail = witness(neg)
    if (n, lam, r) == (4, (2, 1, 1), 2):
        x = sp.Symbol("x")
        SM = sum((x**i * sym_mat(m, K0) for i, K0 in enumerate(A)), sp.zeros(m))
        assert sp.factor(SM.det() / (x * (x + 1) ** 3)).is_number
        assert SM.subs(x, 0).rank() == 3 and SM.subs(x, -1).rank() == 1
    return dict(
        difference_and_sum_degrees=[len(T0) - 1, len(G0) - 1],
        projected_products_hash=hashdata([[obj(x) for x in f] for f in (T0, T1, G0, G1)]),
        mixed_but_not_self=fail,
        scalar_arc_self=True,
    )


def full21():
    n = 3
    lam = (2, 1)
    d = 8
    A, B, C, Q = adjoint(3)
    R, g0 = primitive_poly(higher(n, lam, ident(64)))
    G, g1 = primitive_poly(higher(n, lam, ident(64), True))
    assert not equal(R, G) and not res(R, G, [Q], [Q], d)
    Vs = [(sp.Rational(-1, 2), plus(A, scale(2, B))), (sp.Rational(1, 2), A)]
    vals = {}
    for t, T in Vs:
        v1 = fixed(res(R, G, [Q], [T], d), t)
        assert not fixed(res(R, G, [T], [T], d), t) or not plus(
            *(scale(t**i, M) for i, M in fixed(res(R, G, [T], [T], d), t).items())
        )
        vals[str(t)] = witness({(i, 0): m for i, m in v1.items()})
    t, X = Vs[0]
    w, Y = Vs[1]
    s = fixed(res(R, G, [X], [Y], d), w)
    extra = plus(*(scale(t**i, M) for i, M in s.items()))
    assert not extra and not any(vals.values())
    for u0, U in Vs:
        reverse = {(j, i): M for (i, j), M in res(R, G, [U], [Q], d).items()}
        assert not fixed(reverse, u0)
        for v0, V in Vs:
            ev = fixed(res(R, G, [U], [V], d), v0)
            assert not plus(*(scale(u0**i, M) for i, M in ev.items()))
    X = pval(G, 7)
    assert mul(X, flip(d)) == mul(flip(d), X)
    for L in [X, mul(flip(d), X)]:
        reshaped = {((i // d) * d + j // d, (i % d) * d + j % d): c for (i, j), c in L.items()}
        assert sym_mat(d * d, reshaped).rank() == d * d
    return dict(
        ambient=729,
        dimensions=64,
        coefficient_rank_at_seven=d * d,
        braided_rank_at_seven=d * d,
        ordered_pairs=True,
        primitive_gcd_outer=[g0, g1],
        degree=[len(R) - 1, len(G) - 1],
        hash=hashdata([[obj(x) for x in f] for f in (R, G)]),
        failed_extension=vals,
        pair_extra_nonzero=bool(extra),
    )


def spin():
    from spin5 import u, v, p, q, eq, E

    A = sp.diag((p + u) * (q + u), (p - u) * (q + u), (p - u) * (q - u))
    X = eq(A, A.subs(u, v))
    assert all(sp.expand(x.subs(q, p - 1)) == 0 for x in X)
    assert (
        sp.factor(X[2, 4] / (8 * u * v * (u - v) * (u + v) * (p - q - 1)) - (p - v) * (q + u)) == 0
    )
    K = sp.eye(3) + p * u * E + (p**2 * u**2 / 2 + q * u) * E**2
    Y = eq(K, K.subs(u, v))
    assert sp.expand(Y[0, 2] - 2 * u * v * (4 * q + p**2) * (u - v) * (u + v)) == 0
    assert all(sp.expand(x.subs(q, -(p**2) / 4)) == 0 for x in Y)
    assert all(sp.expand(x) == 0 for x in eq(E**2, E**2))
    return dict(semisimple="q=p-1", nilpotent="q=-p^2/4", singular="E^2")


def test():
    records = []
    reduced = []
    for lam in [(2, 1), (2, 2), (3, 1), (2, 1, 1)]:
        for n in [3, 4] if lam != (2, 1, 1) else [4]:
            reg = regular(n, lam)
            if lam == (2, 1):
                assert reg["flip_violation"]
            reduced.append(dict(N=n, shape=lam, same_value_primitive_flip=True, **reg))
            for r in [1] if n == 3 else [1, 2] if lam != (2, 1, 1) else [2]:
                x, K, jumps = kernel_model(n, lam, r)
                x["controlled_self"] = selfcheck(n, lam, r, K)
                records.append(x)
    return dict(
        all_spins=all_spins(),
        symmetric_ambient=nonbinary_cases(),
        rank_one_columns=run_columns(),
        calibrations=calibration(),
        cases=records,
        highest_products=reduced,
        adjoint=adjoint21(),
        full_9_crossings=full21(),
        spin=spin(),
        unequal=[cross(a, b) for a, b in [((2, 1), (2, 2)), ((2, 2), (2, 1)), ((2, 1), (1, 1))]],
    )


if __name__ == "__main__":
    print(json.dumps(test(), indent=2, default=str))
