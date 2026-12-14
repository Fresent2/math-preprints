"""Test the normalized second-order expression on formal colour patterns.
No ambient matrices or solver functions are used. A positive label is a U-colour
and 0 is the fixed last colour. Repeated positive colours follow by substitution.
"""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sympy as sp
import json

if not __debug__:
    raise RuntimeError("Assertions required")
x, y, n, w = sp.symbols("x y N d")


def swap(e, i, j):
    a = list(e)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def bulk(X, t):
    Y = defaultdict(int)
    for (h, e), a in X.items():
        Y[h, e] += t * a
        if h < 3:
            Y[h + 1, swap(e, 0, 1)] += 2 * a
    return Y


def boundary(X, j, t):
    # x=2w_1, y=2w_2. Factor 8 N^2 t^2 removed from both sides.
    # d parametrizes a common O(hbar) change of the two spectral labels.
    Y = defaultdict(int)
    for (h, e), b in X.items():
        tau = -1 if e[j] else 1
        Y[h, e] += b * 8 * n * n * t * t * tau
        if h == 3:
            continue

        def action(e):
            yield e, -n * (n - 2) - 9 * tau
            if e[j]:
                yield swap(e, j, 2), -8 * n

        for f, a in action(e):
            Y[h + 1, f] += b * 4 * n * t * a
            if h >= 2:
                continue
            Y[h + 2, f] += b * 8 * w * n * a
            for g, c in action(f):
                Y[h + 2, g] += b * tau * a * c
    return Y


def residual(e):
    X = {(0, e): sp.Integer(1)}
    Y = bulk(boundary(bulk(boundary(X, 1, y), x + y), 0, x), x - y)
    Z = boundary(bulk(boundary(bulk(X, x - y), 0, x), x + y), 1, y)
    out = {}
    for k in sorted(set(Y) | set(Z)):
        p = sp.expand(Y[k] - Z[k])
        if p:
            assert k[0] == 3 and p.subs(w, 0) == 0
            out[k] = sp.factor(p)
    return out


def check(data):
    out = []
    for a, b in product((0, 1), (0, 2)):
        e = (a, b, 3)
        bad = residual(e)
        out.append(
            dict(source=e, third_order_zero=True, defect=[[k[1], str(p)] for k, p in bad.items()])
        )
    assert any(z["defect"] for z in out)
    # Match the first matrix element from the shared-space calculation.
    for row in data["vector"]:
        N = row["N"]
        k = row["untransported_h3"]

        def state(j):
            l, q = divmod(j, N - 1)
            a, b = divmod(l, N)
            return ((a + 1) % N, (b + 1) % N, q + 1)

        f, e = map(state, k["entry"])
        p = residual(e)[3, f].subs({n: N, w: sp.Rational(N, 8)})
        assert sp.Poly(p, x, y).coeff_monomial(tuple(k["uv"])) == k["coefficient"]
        assert row["two_exchange_residual_h_orders"] == [4, 5] and row["naive"]["coefficient"] == 2
    return dict(
        variables="x,y twice the two coordinates, d the common shift, N formal",
        formal_colour_patterns=out,
    )


if __name__ == "__main__":
    data = json.loads(
        (Path(__file__).resolve().parent.parent / "data/certificate.json").read_text("utf8")
    )
    print(json.dumps(check(data), indent=2))
