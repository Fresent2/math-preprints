"""Full two-variable equations, projective reconstruction and exceptional ranks."""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

import json
from exterior import *
import sympy as s


def record(n, label, coeff, ok=True, points=()):
    d = comb(n, 2)
    while len(coeff) > 1 and not coeff[-1]:
        coeff = coeff[:-1]
    r = re(d, bulk(n), coeff)
    assert ok == bool(not r), (n, label, witness(r))
    u = s.symbols("u")
    P = sum((sym_mat(d, m) * u**i for i, m in enumerate(coeff)), s.zeros(d))
    # rank() is over the rational function field, with exact polynomial pivots.
    rank = P.rank()
    at = {str(t): P.subs(u, t).rank() for t in points}
    return dict(
        N=n,
        name=label,
        entries=[[[i, j, z] for (i, j), z in m.items()] for m in coeff],
        vanishing=not r,
        full_residual=serialize_residual(r),
        first_failure=witness(r),
        generic_rank=rank,
        finite_ranks=at,
        leading_rank=sym_mat(d, coeff[-1]).rank(),
    )


def linear(n, L):
    """Dimension of the first commutant, retaining all d^2 variables.
    Contract the actual R1 coefficient, with no prescribed n-block support.
    """
    d = comb(n, 2)
    U = bulk(n)[1]
    I = ident(d)
    X = kron(L, I, d)
    h = plus(mul(U, X), mul(X, U))
    pieces = defaultdict(dict)
    for (row, col), w in h.items():
        pieces[row // d, col // d][row % d, col % d] = w
    rows = {}
    for M in pieces.values():
        M1 = kron(M, I, d)
        M2 = kron(I, tr(M), d)
        A = plus(M1, scale(-1, M2))
        lines = defaultdict(dict)
        for (i, j), w in A.items():
            lines[i][j] = w
        for r in lines.values():
            rows[tuple(sorted(r.items()))] = r
    a = s.SparseMatrix(
        len(rows), d * d, {(i, j): w for i, r in enumerate(rows.values()) for j, w in r.items()}
    )
    ns = a.nullspace()
    return dict(
        unknowns=d * d,
        rows=len(rows),
        nullity=len(ns),
        basis=[[[int(j) // d, int(j) % d, str(v)] for (j, _), v in M.todok().items()] for M in ns],
    )


def fixed(n, K, a):
    """Build E(X,K(a);a,a) by testing the entire matrix-unit basis."""
    d = comb(n, 2)
    U = ident(d)
    X = pval(bulk(n), 0)
    Y = pval(bulk(n), 2 * a)
    B = kron(U, pval(K, a), d)
    rows = defaultdict(dict)
    for j in range(d * d):
        A = kron({divmod(j, d): 1}, U, d)
        E = plus(mul(mul(X, A), mul(Y, B)), scale(-1, mul(mul(B, Y), mul(A, X))))
        for ij, z in E.items():
            rows[ij][j] = z
    M = s.SparseMatrix(
        len(rows), d * d, {(i, j): v for i, t in enumerate(rows.values()) for j, v in t.items()}
    )
    vec = sym_mat(d, pval(K, a)).reshape(d * d, 1)
    assert M * vec == s.zeros(M.rows, 1) and vec != s.zeros(d * d, 1)
    rk = M.to_DM().rank()
    assert rk == d * d - 1
    return dict(point=a, unknowns=d * d, nonzero_rows=M.rows, rank=rk)


def test():
    out = {}
    log = []
    diag = lambda v: {(i, i): a for i, a in enumerate(v) if a}
    for n in (4, 5, 6):
        e = edges(n)
        d = len(e)
        if n == 4:
            f = [1] + [0] * 4 + [1]
            for name, K, t, m in [
                ("D2a", [ident(d), diag([2 - 4 * x for x in f])], s.Rational(1, 2), 4),
                (
                    "D2b",
                    [scale(2, ident(d)), diag([3] + [-1] * 4 + [-3]), diag([1] + [-1] * 4 + [1])],
                    -1,
                    5,
                ),
            ]:
                res = record(n, name, K, True, [t])
                assert res["finite_ranks"][str(t)] == m and res["generic_rank"] == 6
                log.append(res)
            continue
        I = ident(n - 2)
        J = {(0, n - 1): 1, (1, n - 2): 1}
        A = exterior(n, J)
        H = diag([1] + [-1] * (n - 3))
        K = [corner(n, plus(scale(2, I), H)), corner(n, scale(2, H))]
        r = record(n, "semisimple flag", K, True, [s.Rational(-3, 2), s.Rational(1, 2)])
        assert r["generic_rank"] == n - 2 and list(r["finite_ranks"].values()) == [n - 3, 1]
        log.append(r)
        D = {(0, n - 3): 1}
        log.append(
            record(
                n, "nilpotent flag", [corner(n, plus(I, D)), corner(n, scale(2, D))], True, [0, 1]
            )
        )
        log.append(
            record(
                n,
                "nilpotent fusion",
                [scale(2, ident(d)), plus(scale(2, lie(n, J)), A), scale(2, A)],
                True,
                [0, 1, -1],
            )
        )
        log.append(
            record(n, "missing scalar", [{}, plus(scale(2, lie(n, J)), A), scale(2, A)], False)
        )
        log.append(record(n, "wrong shift", [corner(n, I), corner(n, H)], False))
        # Parameter-dependent conjugation by I+uX with X^2=0
        X = lie(n, {(2, 0): 1})
        log.append(
            record(
                n,
                "moving plane",
                [A, plus(mul(X, A), scale(-1, mul(A, X))), scale(-1, mul(mul(X, A), X))],
                False,
            )
        )
        counts = [sum(a >= 2 for a in b) for b in e]
        log.append(
            record(
                n,
                "semisimple fusion",
                [
                    scale(2, ident(d)),
                    diag([[3, -1, -3][j] for j in counts]),
                    diag([[1, -1, 1][j] for j in counts]),
                ],
                True,
                [-2, -1, 1, 2],
            )
        )
        if n == 5:
            out["reconstruction"] = fixed(n, K, 3)
            out["centralizers"] = {
                key: linear(n, m)
                for key, m in [
                    ("one", A),
                    ("scalar flag", corner(n, I)),
                    ("split flag", corner(n, H)),
                ]
            }
            assert [v["nullity"] for v in out["centralizers"].values()] == [6, 2, 3]
        if n == 6:
            log.append(record(n, "rank two constant", [corner(n, {(0, 2): 1, (1, 3): 1})]))
            log.append(record(n, "three plane", [exterior(n, {(j, 3 + j): 1 for j in range(3)})]))
    from jets2 import jets
    from orth2 import orthogonal, diagonal_pair

    out["jets"] = jets()
    out["orthogonal"] = orthogonal()
    out["orthogonal_block"] = diagonal_pair()
    out["extra_reconstruction"] = []
    for n in (4, 5):
        A = exterior(n, {(0, n - 1): 1, (1, n - 2): 1})
        for t in [s.Rational(-n, 2), s.Rational(1 - n, 2)]:
            r = fixed(n, [A], t)
            r["N"] = n
            r["point"] = str(r["point"])
            out["extra_reconstruction"].append(r)
    out["cases"] = log
    return out


if __name__ == "__main__":
    print(json.dumps(test(), ensure_ascii=True, indent=2))
