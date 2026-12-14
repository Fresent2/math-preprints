"""Transfer-matrix detector of the missing self-extension, all n >= 3."""

import argparse
from math import isqrt

import sympy as sp
from certificate import store_or_compare


def verify():
    n, m, a, b = sp.symbols("n m a b")

    def term(j):
        return ((a - n + 1) ** j - (a - n + 1 - m) ** j + b**j - (b + m) ** j) / j

    h2 = term(2) / n
    h3 = term(3) / n + (n - 1) * h2
    h4 = term(4) / n - (n - 1) * (2 * n - 1) * h2 / 2 + 3 * (n - 1) * h3 / 2
    v = m * (a - b) / n
    L = [
        sp.factor(x)
        for x in [v - h2, v * (a + b) - h3, v * (a * a + b * b + a * b) - v * v / 2 - h4]
    ]
    assert sp.cancel(L[1] - (a + b) * m * (m + n - 1) / n) == 0
    d = sp.diff(L[2], a) - sp.diff(L[2], b)
    f, g = [sp.factor(d.subs(a, b + m - 1 + t) * n**2 / m) for t in [0, n]]
    assert sp.expand(f - ((n - 2) * m**2 - (3 * n - 2) * m - n * (n - 1) * (n + 1))) == 0
    assert (
        sp.expand(g - ((n - 2) * m**2 + (n - 1) * (3 * n - 2) * m + n * (n - 1) * (2 * n - 1))) == 0
    )
    disc = sp.discriminant(f, m)
    assert sp.expand(f.subs(m, n + 2)) == -(n**2) - 7 * n - 4
    assert sp.expand(f.subs(m, n + 3)) == n**2 - 9 * n - 12
    D = [int(disc.subs(n, i)) for i in range(3, 11)]
    assert all(isqrt(i) ** 2 != i for i in D)
    return dict(log_trace=list(map(str, L)), minus=str(f), plus=str(g), small_discriminants=D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/transfer.json", verify(), opt.save)
