"""Independent truncated logarithmic difference equations over Q.
The spectral variable is u=z/hbar. Coefficients are in u^{-1}.
"""

from math import comb
from fractions import Fraction as Q
from itertools import combinations


def scalars(n, L=10):
    b = Q(n - 2, 4)

    def log(c):
        return [Q(0)] + [(-1) ** (j + 1) * Q(c) ** j / j for j in range(1, L + 1)]

    def add(*a):
        return [sum(z, Q(0)) for z in zip(*a)]

    def sub(a):
        return [-w for w in a]

    def change(a, c=0, s=1):
        return [a[0]] + [
            sum(
                z * Q((-c) ** (j - i) * comb(j - 1, i - 1), s**j)
                for i, z in enumerate(a[1 : j + 1], 1)
            )
            for j in range(1, L + 1)
        ]

    def multi(f):
        return add(*(change(f, i) for i in range(n)))

    def solve(a):
        g = [Q(0)] * (L + 1)
        for j in range(1, L + 1):
            g[j] = (a[j] - multi(g)[j]) / n
        assert multi(g) == a
        return g

    f = solve(add(log(n - 1), sub(log(n))))
    assert not any(add(f, change(f, 0, -1), log(1), log(-1)))
    d = add(
        log(n - 1 - b),
        *(log(i + b) for i in range(1, n)),
        *(sub(log(i)) for i in range(n)),
        *(change(add(f, log(-1)), i + j, 2) for i, j in combinations(range(n), 2)),
    )
    g = solve(sub(d))
    assert not any(add(g, change(g, 0, -1), log(b), log(-b)))
    assert f[1] == Q(-1, n) and g[1] == Q(-1, 4 * n)
    return dict(N=n, order=L, log_f=list(map(str, f[1:])), log_g=list(map(str, g[1:])))
