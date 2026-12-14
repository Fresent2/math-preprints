"""Rank-one theorem: direct construction at every non-full column.
Basis projections use restriction to GL(n-1) from generators, independently
of the computation of the mixed linear kernel. Exact rational elimination."""

from young import *
from fibres import obj, hashdata
from functools import cache
from wedge import factorial


def branch(D):
    n = D["n"]
    m = n - 1
    d = D["dim"]
    g = D["A"]
    raising = [g[j, j + 1] for j in range(m - 1)]
    vals, _, _ = elim([c for R in raising for c in rows_dict(R).values()], d)
    cols = []
    data = []
    for highest in vals:
        wts = {tuple(D["keys"][i].count(j) for j in range(m)) for i in highest}
        assert len(wts) == 1
        wt = next(iter(wts))
        dim = weyl(m, wt)
        v = {(i, 0): z for i, z in highest.items()}
        queue = [v]
        inds = {}
        while queue:
            f = queue.pop()
            while f:
                a = min(f)
                if a not in inds:
                    f = {k: nz(Fr(z, f[a])) for k, z in f.items()}
                    inds[a] = f
                    queue.extend(mul(tr0, f) for tr0 in [g[j + 1, j] for j in range(m - 1)])
                    break
                f = plus(f, scale(-f[a], inds[a]))
        assert len(inds) == dim
        data.append((wt, list(range(len(cols), len(cols) + dim))))
        cols.extend(inds.values())
    assert len(cols) == d
    Y = {(i, k): z for k, X in enumerate(cols) for (i, j), z in X.items()}
    L = {a: nz(Fr(z)) for a, z in sym_mat(d, Y).inv().todok().items()}
    result = {}
    for wt, ix in data:
        E = {(i, j): z for (i, j), z in Y.items() if j in ix}
        P = mul(E, L)
        assert wt not in result and mul(P, P) == P
        assert all(not comm(P, g[i, j]) for i in range(m) for j in range(m))
        result[wt] = P
    assert plus(*result.values()) == ident(d)
    return result


def verify_columns(n, lam, twist=0):
    D = model(n, lam)
    d = D["dim"]
    rates = graded(D, 1)
    # independent Smith calculation and actual fixed fibres before twisting
    fixed = {}
    profiles = []
    for j, Q in sorted(rates["gr"].items()):
        Z = solvegr(Q)
        if j < lam[0]:
            assert Z["B"].rank() == len(Q["basis"])
            assert sum(map(len, Z["fixed"].values())) <= len(Q["basis"])
            for z in Z["s"]:
                assert sp.degree(sp.gcd(z, sp.diff(z, v)), v) == 0
            for s0, bs in Z["fixed"].items():
                assert s0 - twist not in fixed
                fixed[s0 - twist] = (j, len(bs))
        profiles.append(
            [
                j,
                len(Q["basis"]),
                [str(sp.factor(sp.Poly(z, v).monic().as_expr())) for z in Z["s"] if z.has(v)],
            ]
        )
    G = branch(D)
    sh = [i + twist for i in (list(lam) + [0] * (n - len(lam)))]
    assert len(lam) < n
    h = sh[0] - sh[-1]
    eta = sh[1:]
    zeta = 23
    j1 = {(0, n - 1): 1}
    J = kron(j1, ident(d), d)
    slope = kron(plus(ident(n), {(n - 1, n - 1): -2}), ident(d), d)
    E = D["A"][0, n - 1]
    A = plus(Cmat(D), scale(twist, ident(n * d)))
    ep = []
    for c in range(1 + sh[-1], sh[0] + 1):
        i = sum(w >= c for w in sh)
        step = c - sh[i]
        t = Fr(i - c - sh[-1], 2)
        j = h - step
        assert sp.Rational(t) in fixed and fixed[sp.Rational(t)][0] == j
        S = plus(A, scale(t, ident(n * d)))

        def factorcoef(z, wt):
            nu = tuple(a + twist for a in wt)
            p = sum(nu) - sum(eta)
            for ii, (a, b) in enumerate(zip(eta, nu), 1):
                for y in range(a + 1, b + 1):
                    z *= zeta + t + y - ii
            for ss in range(p + 1, h + 1):
                z *= zeta - t - sh[0] + ss
            return z

        coeff = {wt: factorcoef(1, wt) for wt in G}
        T = plus(*(scale(coeff[w], M) for w, M in G.items()))
        Y = kron(ident(n), T, d)
        assert comm(slope, mul(S, mul(Y, S))) == scale(2 * zeta, comm(S, Y))
        assert not plus(mul(slope, comm(S, Y)), mul(comm(S, Y), slope))
        for j0 in range(j):
            T = comm(E, T)
        assert T and not comm(E, T)
        H = factor(T)
        trk = sym_mat(d, H).rank()
        assert all(D["keys"][a].count(0) - D["keys"][b].count(0) == j for a, b in H)
        Y = kron(ident(n), H, d)
        assert not comm(plus(mul(J, A), mul(A, J)), Y)
        assert not comm(J, mul(S, mul(Y, S)))
        ep.append(
            dict(
                column=c,
                height=i,
                distance=step,
                v=str(t),
                degree=j,
                extra_dimension=fixed[sp.Rational(t)][1],
                constructed_rank=trk,
                constructed=obj(H),
            )
        )
    assert len(ep) == len(fixed) == h
    return dict(
        n=n,
        partition=sh,
        twist=twist,
        unknowns=d * d,
        zeta=zeta,
        interlacing_components=[list(w) for w in sorted(G)],
        smith_before_twist=profiles,
        columns=ep,
    )


def run_columns():
    return [
        verify_columns(*x)
        for x in [
            (3, (2, 1)),
            (3, (3, 1), 1),
            (4, (2, 2)),
            (4, (2, 1, 1)),
            (4, (3, 2)),
            (4, (3, 2, 1)),
            (5, (1, 1, 1)),
            (4, (3,)),
            (5, (2, 1)),
            (2, (3,), 2),
        ]
    ]
