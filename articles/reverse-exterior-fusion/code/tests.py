"""Recover untrimmed exterior fusion by independent interpolation in rho_k(H).
No word matrix, projection or bulk operator is imported from the runner.
The auxiliary square root disappears symbolically before c=0 is used.
"""

import json, re
from itertools import combinations
from functools import cache
from math import factorial, comb
from pathlib import Path
from collections import Counter
import sympy as sp

if not __debug__:
    raise RuntimeError("Assertions required")

x, e, s, t, b, Y = sp.symbols("x e s t b Y")


@cache
def lagrange(k):
    def f(p):
        return sp.prod(s + (x + k - 1 - 2 * j) * t / 2 for j in range(p)) * sp.prod(
            s - (x + k - 1 - 2 * j) * t / 2 for j in range(k - p)
        )

    pol = sp.cancel(
        sum(
            f(p)
            * sp.prod((Y - (2 * q - k) * t) / (2 * (p - q) * t) for q in range(k + 1) if p != q)
            for p in range(k + 1)
        )
    )
    terms = sp.Poly(pol, t).terms()
    assert all(i[0] % 2 == 0 for i, z in terms)
    return sp.Poly(sum(z * b ** (i[0] // 2) for i, z in terms), Y)


def inspect(c):
    n, k = c["N"], c["k"]
    X = sum(int(v) * e ** int(j) for j, v in c["xi"].items())
    A = sp.zeros(n)
    for j, u in c["H"].items():
        for i, l, v in u:
            A[i, l] += v * e ** int(j)
    B = A * A
    assert B == sp.eye(n) * B[0, 0]
    pairs = list(combinations(range(n), k))
    d = len(pairs)
    M = sp.zeros(d)
    for j, word in enumerate(pairs):
        for p, u in enumerate(word):
            for v in range(n):
                if not A[v, u]:
                    continue
                w = word[:p] + (v,) + word[p + 1 :]
                if len(set(w)) < k:
                    continue
                ind = pairs.index(tuple(sorted(w)))
                M[ind, j] += A[v, u] * (-1) ** abs(sorted(w).index(v) - p)
    F = sp.zeros(d)
    for coeff in lagrange(k).all_coeffs():
        F = M * F + coeff.subs({s: X, b: B[0, 0]}) * sp.eye(d)
    mult = (
        (-1) ** comb(k, 2)
        * 2**k
        * factorial(k)
        * sp.prod(x + i + j - k for i, j in combinations(range(k), 2))
    )
    raw = sp.zeros(d)
    for a, g, i, j, z in c["fused_all_orders"]:
        raw[i, j] += sp.Rational(z) * x**a * e**g
    assert (raw - F * mult).applyfunc(sp.expand) == sp.zeros(d)
    y = c["leading"]
    low = sp.zeros(d)
    for a, L in enumerate(y["primitive"]):
        for i, j, z in L:
            low[i, j] += z * x**a
    assert low.rank() == y["rank"]
    if not re.fullmatch(r"[0-9x ()*+\-/]+", str(y["gcd"])):
        raise ValueError("gcd expression")
    assert (
        raw.applyfunc(lambda z: z.expand().coeff(e, y["order"]))
        - low * sp.sympify(y["gcd"], locals={"x": x})
    ).applyfunc(sp.expand) == sp.zeros(d)
    return dict(
        N=n,
        k=k,
        label=c["kind"],
        terms=len(c["fused_all_orders"]),
        weight=c["weight"],
        earliest=y["order"],
        raw_scalar=str(mult),
    )


def check(data):
    out = [inspect(z) for z in data["arcs"]]
    assert len(out) >= 8 and data["coherence"]["wrong_pair"]["coefficient"] == -40
    return dict(untrimmed=out, interpolation="rho_k(H) spectrum with t^2 eliminated")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(
        json.dumps(check(json.loads((root / "data/certificate.json").read_text("utf8"))), indent=2)
    )
