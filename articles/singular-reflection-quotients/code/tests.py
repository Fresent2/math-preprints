"""Independent tests of multiplication tables and finite-dimensional ranks."""

from pathlib import Path
from itertools import product
from math import comb
import sympy as sp
import json

if not __debug__:
    raise RuntimeError("Assertions required")


def chart(q):
    c = q["chart"]
    d = q["b"] ** 2
    n = q["n"]
    L = [sp.SparseMatrix([[sp.Rational(z) for z in y] for y in t]).T for t in c["table"]]
    assert len(L) == d and L[0] == sp.eye(d)
    for i, j in product(range(d), repeat=2):
        z = L[i][:, j]
        assert L[i] * L[j] == sum((z[k] * L[k] for k in range(d) if z[k]), sp.zeros(d))
    # The trace form of the left regular representation is nondegenerate.
    tr = sp.Matrix([t.trace() for t in L])
    G = sp.Matrix.vstack(*(tr.T * T for T in L))
    assert G.rank() == d
    R = [sp.SparseMatrix.hstack(*(t[:, i] for t in L)) for i in range(d)]
    C = sp.SparseMatrix.vstack(*(u - v for u, v in zip(L, R)))
    assert C.to_DM().rank() == d - 1
    X = [
        sum((sp.Rational(a) * L[k] for k, a in enumerate(row) if sp.Rational(a)), sp.zeros(d))
        for row in c["generators"]
    ]
    for i, w in enumerate(c["words"]):
        Z = sp.eye(d)
        for k in w:
            Z = Z * X[k]
        assert Z == L[i]
    assert q["mixed_rank"] == (n * q["b"]) ** 2 - 1
    return dict(
        n=n, p=q["p"], dimension=d, associative_triples=d**3, centre_dimension=1, trace_rank=d
    )


def check(data):
    for q in data["shared"]:
        a = q["N"] - 2 * q["r"]
        b = q["k"] - q["r"]
        d = comb(a, b)
        assert q["shared_dim"] == a * comb(q["N"], q["k"]) ** 2
        assert q["generic_one"] == a * d and q["generic_pair"] == a * d * d
        assert q["exact_mixed"] and q["exact_full_residual"] and q["wrong_shift"]["coefficient"]
        W = sp.SparseMatrix(a, a, {(i, j): z for i, j, z in q["commutator_2A"]})
        assert W.trace() == 0 and W.rank() > 0 and q["boundary_commutant"] == 1
    for q in data["outer"]:
        assert (
            q["rank"] == comb(q["r"], min(q["k"], q["n"] - q["k"])) and q["noncommuting_failure"]
        )
    for q in data["oscillator"]:
        assert q["RTT"] == q["reflection"] == q["n"] ** 4 and q["wrong_inverse"]
    for p in data["pivots"]:
        assert p["commute"] and p["product"] and p["bad_translation"]["value"]
    return dict(
        matrix_algebras=[chart(x) for x in data["finite"]], shared_rank_tests=len(data["shared"])
    )


if __name__ == "__main__":
    data = json.loads(
        (Path(__file__).resolve().parent.parent / "data/certificate.json").read_text("utf8")
    )
    print(json.dumps(check(data), indent=2))
