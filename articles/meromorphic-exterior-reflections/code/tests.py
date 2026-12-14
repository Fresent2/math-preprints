"""Independent column calculation. No import from the main solver.
Build the linear coefficient of R from the gl_N trace Casimir, never
from wedge contraction. Keep all tensor outputs and both spectral degrees.
"""

from itertools import combinations
from collections import defaultdict, Counter
from functools import cache
from math import comb
from pathlib import Path
import json
import sympy as sp

if not __debug__:
    raise RuntimeError("Assertions required")


@cache
def bulk_action(n):
    basis = list(combinations(range(n), 2))
    # A[i,j] is the ordered-pair column of I+Omega.
    A = {}
    for i, (x, y) in enumerate(basis):
        for j, (a, b) in enumerate(basis):
            out = Counter({(i, j): 1})
            for r in range(2):
                for s in range(2):
                    left = [x, y]
                    right = [a, b]
                    left[r], right[s] = right[s], left[r]
                    if left[0] == left[1] or right[0] == right[1]:
                        continue
                    z = 1 if (left[0] < left[1]) == (right[0] < right[1]) else -1
                    out[basis.index(tuple(sorted(left))), basis.index(tuple(sorted(right)))] += z
            A[i, j] = [(i0, j0, v) for (i0, j0), v in out.items() if v]
    return A


def audit_res(n, M):
    A = bulk_action(n)
    d = comb(n, 2)
    cols = defaultdict(list)
    for k, m in enumerate(M):
        for i, j, t in m:
            cols[j].append((k, i, t))

    def step(x, op):
        out = defaultdict(int)
        for (i, j, p, q), t in x.items():
            if t == 0:
                continue
            if op == "L":
                for k, a, z in cols[i]:
                    out[a, j, p + k, q] += z * t
            elif op == "R":
                for k, a, z in cols[j]:
                    out[i, a, p, q + k] += z * t
            else:
                # t^2 I + t (I+Omega) + 2P with t=u+(op)v.
                out[j, i, p, q] += 2 * t
                out[i, j, p + 2, q] += t
                out[i, j, p + 1, q + 1] += 2 * op * t
                out[i, j, p, q + 2] += t
                for a, b, z in A[i, j]:
                    out[a, b, p + 1, q] += z * t
                    out[a, b, p, q + 1] += op * z * t
        return out

    terms = []
    for i, j in A:
        e = {(i, j, 0, 0): 1}
        left = step(step(step(step(e, "R"), 1), "L"), -1)
        right = step(step(step(step(e, -1), "L"), 1), "R")
        for key, t in right.items():
            left[key] -= t
        terms.extend([p, q, a * d + b, i * d + j, z] for (a, b, p, q), z in left.items() if z)
    return sorted(terms)


def smith(d, M):
    from sympy.matrices.normalforms import smith_normal_form

    u = sp.Symbol("u")
    X = sp.zeros(d)
    for k, m in enumerate(M):
        for i, j, z in m:
            X[i, j] += z * u**k
    normal = smith_normal_form(X, domain=sp.QQ.poly_ring(u))
    entries = [sp.Poly(z, u, domain=sp.QQ).monic().as_expr() for z in normal.diagonal() if z]
    return entries, u


def check(data):
    records = data.get("records", data.get("cases"))
    constant = "records" in data
    out = []
    bad = 0
    for c in records:
        n = int(c["N"])
        d = comb(n, 2)
        K = c["entries"]
        if constant:
            K = [K]
        E = audit_res(n, K)
        assert E == c["full_residual"]
        assert (not E) == c.get("zero", c.get("vanishing"))
        bad += int(bool(E))
        factors, u = smith(d, K)
        assert len(factors) == c.get("rank", c.get("generic_rank"))
        for t, k in c.get("finite_ranks", {}).items():
            assert sum(1 for v in factors if v.subs(u, sp.Rational(t)) != 0) == k
        out.append(
            dict(
                N=n,
                case=c.get("label", c.get("name")),
                residual_terms=len(E),
                rank=len(factors),
                elementary_factors=dict(Counter(str(sp.factor(f)) for f in factors)),
            )
        )
    if constant:
        assert len(out) >= 95
        for n, v in data["spectra"].items():
            assert (
                sorted({r["rank"] for r in out if r["N"] == int(n) and not r["residual_terms"]})
                == v
            )
    else:
        assert len(out) >= 18
    assert bad > 0
    return dict(column_checks=len(out), negative_controls=bad, smith_data=out)


if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "data" / "certificate.json"
    print(json.dumps(check(json.loads(path.read_text("utf8"))), indent=2))
