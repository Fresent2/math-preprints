"""Reconstruct mixed reflection kernels without a support ansatz."""

from fusion5 import *
from ad5 import adjoint
from hashlib import sha256
import json


def obj(M):
    return [[int(i), int(j), str(z)] for (i, j), z in sorted(M.items()) if z]


def combo(q, Ms):
    return plus(*(scale(t, M) for M, t in zip(Ms, q) if t))


def hashdata(a):
    return sha256(json.dumps(a, sort_keys=True, default=str).encode("ascii")).hexdigest()


def fixed(Q, t):
    return {
        i: w
        for i in sorted(set(i for i, j in Q))
        if (w := plus(*(scale(t**j, M) for (h, j), M in Q.items() if h == i)))
    }


def extreme(D, r):
    n = D["n"]
    wt = [sum((x < r) - (x >= n - r) for x in a) for a in D["keys"]]
    m = max(wt)
    return [i for i, z in enumerate(wt) if z == m], [i for i, z in enumerate(wt) if z == -m]


def Ecol(idx):
    return {(j, i): 1 for i, j in enumerate(idx)}


def submat(M, A, B):
    return mul(tr(Ecol(A)), mul(M, Ecol(B)))


def adjoint21():
    A, B, C, Q = adjoint(3)
    assert not C
    X = plus(A, scale(2, B))
    for t, K, rk in [(sp.Rational(-1, 2), X, 4), (sp.Rational(1, 2), A, 3)]:
        M = mixed_check(3, (2, 1), 1, [K])
        assert not fixed(M, t) and fixed(M, 0) and sym_mat(8, K).rank() == rk
    assert not mixed_check(3, (2, 1), 1, [Q])
    return dict(ranks=[4, 3, 1], extra_minus=obj(X), extra_plus=obj(A), all=obj(Q))


def calibration():
    tests = []
    for n, r, lam in [(4, 2, (1, 1)), (4, 1, (1, 1, 1)), (3, 1, (3,)), (4, 2, (3,))]:
        D = model(n, lam)
        G = graded(D, r)
        k = sum(lam)
        jumps = set()
        m = min(n - k, r, k) if lam[0] == 1 else k
        for j, g in G["gr"].items():
            Z = solvegr(g)
            jumps.update(Z["fixed"])
        sign = 1 if lam[0] == 1 else -1
        assert jumps == {sp.Rational(sign * (k - 1 - j), 2) for j in range(m)}
        tests.append([n, lam, r, sorted(map(str, jumps))])
    return tests


def kernel_model(n, lam, r):
    D = model(n, lam)
    d = D["dim"]
    G = graded(D, r)
    top = max(G["gr"])
    alpha = list(lam) + [0] * (n - len(lam))
    m = sum(alpha[:r]) - sum(alpha[-r:])
    assert top == m
    H, L = extreme(D, r)
    a = weyl(r, alpha[:r])
    b = weyl(r, alpha[-r:])
    q = weyl(n - 2 * r, alpha[r : n - r])
    assert len(H) == len(L) == a * b * q
    report = []
    jumps = {}
    nfree = 0
    for j, x in sorted(G["gr"].items()):
        sol = solvegr(x)
        R = sol["R"]
        M = x["basis"]
        nfree += len(sol["gen"])
        assert j == top or not sol["gen"]
        # Compare Smith roots with separate point ranks in a range containing
        # all allowed spectral sums for these shapes.
        S = sol["s"]
        poly = sp.Poly(sp.prod(S), v)
        rr = sp.roots(poly, v)
        assert sum(rr.values()) == poly.degree()
        assert all((2 * t).is_Integer for t in rr)
        ks = []
        for t in [sp.Rational(f, 2) for f in range(-4 * lam[0] - 4, 4 * n + 1)]:
            k = R.cols - R.subs(v, t).rank()
            assert k == len(sol["fixed"].get(t, sol["gen"]))
        for t, V in sorted(sol["fixed"].items()):
            bs = [combo(u, M) for u in V]
            for c in bs:
                assert not fixed(mixed_check(n, lam, r, [c]), t)
            jumps.setdefault(t, {})[j] = bs
            strata = []
            for c in bs:
                T = sym_mat(d, c)
                strata.append([T.rank(), T[:, L].rank(), T[H, :].rank()])
            ks.append(dict(v=str(t), basis=[obj(c) for c in bs], ranks_total_bottom_top=strata))
        for w in sol["gen"]:
            U = combo(w, M)
            assert not any(i not in H or k not in L for i, k in U)
            common = sp.lcm([sp.denom(sp.cancel(t)) for t in U.values()])
            UU = {ij: sp.Poly(sp.cancel(t * common), v) for ij, t in U.items()}
            K = [
                {ij: c.nth(i) for ij, c in UU.items() if c.nth(i)}
                for i in range(max(c.degree() for c in UU.values()) + 1)
            ]
            assert not mixed_check(n, lam, r, K)
        report.append(
            dict(
                degree=j,
                first_dimension=len(M),
                first_basis=[obj(U) for U in M],
                pencil_A=sol["A"].tolist(),
                pencil_B=sol["B"].tolist(),
                smith_monic=[str(sp.factor(sp.Poly(f, v).monic().as_expr())) for f in S],
                generic_basis=[obj(combo(w, M)) for w in sol["gen"]],
                extra_fibres=ks,
            )
        )
    assert nfree == q * q
    K, h, g = vector_boundary(n, lam, r)
    assert h == sum(lam) - top and not mixed_check(n, lam, r, K)
    assert sym_mat(d, K[-1]).rank() == a * b * q
    assert (h == 0) == (len(lam) <= r)
    assert len(G["gr"][0]["basis"]) == 1
    for t, cases in jumps.items():
        for j, bs in sorted(cases.items()):
            if len(bs) == 1:
                M = sym_mat(d, bs[0])
                assert M[:, L].rank() == len(L)
            elif (n, lam, r, t) == (4, (2, 2), 1, sp.Rational(1, 2)):
                check22(D, bs, H, L)
            else:
                raise AssertionError((n, lam, r, t, "unchecked extra space"))
    return (
        dict(
            N=n,
            shape=lam,
            r=r,
            dimension=d,
            ambient_unknowns=d * d,
            RREF_keys=D["keys"],
            first_commutant=len(G["H"]),
            first_rank=len(G["piv"]),
            pivot_hash=hashdata([G["rows"], G["piv"]]),
            top=H,
            bottom=L,
            alpha_dim=a,
            mu_dim=q,
            beta_dim=b,
            graded_pencils=report,
            scalar_arc=dict(e_order=h, common_x=g, primitive_K=[obj(t) for t in K]),
            generic_dimension=nfree,
            nonzero_generic_ranks=[a * b * i for i in range(1, q + 1)],
        ),
        K,
        jumps,
    )


def check22(D, Bs, H, L):
    # Matrix units M_11,M_12,M_21,M_22 in the recorded rational basis.
    d = 20
    p, q, c, e = sp.symbols("p q c e")
    T = sym_mat(d, combo([p, q, c, e], Bs))
    U = sp.Matrix([[p, q], [c, e]])
    assert L == [16, 18, 19] and H == [0, 1, 3]
    assert T[[2, 4], [10, 13]] == 6 * U
    assert T[[6, 8], [15, 17]] == 3 * sp.diag(1, 2) * U * sp.diag(1, 2)
    W = T[[7, 11, 9, 12], L]
    X = T[H, [7, 11, 9, 12]]
    assert W == 3 * sp.Matrix([[p, q, 0], [0, p, q], [c, e, 0], [0, c, e]])
    # The two 3 by 3 determinant ideals have zero set det U = 0.
    # Their 2 by 2 minors vanish simultaneously precisely at U=0.
    for M in (W, X):
        for a in (2, 3):
            mi = [
                sp.expand(M[list(i), list(j)].det())
                for i in combinations(range(M.rows), a)
                for j in combinations(range(M.cols), a)
            ]

            def rem(y):
                return sp.rem(y, p * e - q * c, p, q, c, e)

            if a == 3:
                assert all(rem(m) == 0 for m in mi)
            gb = sp.groebner(mi, p, q, c, e, domain=sp.QQ)
            for x in (p, q, c, e):
                assert gb.reduce(x**2 if a == 2 else x * (p * e - q * c))[1] == 0
    assert all(
        i in H or j in L or (i in [2, 4] and j in [10, 13]) or (i in [6, 8] and j in [15, 17])
        for i, j in T.todok()
    )
