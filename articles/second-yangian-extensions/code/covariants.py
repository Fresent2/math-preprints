"""Independent checks of multiplicities by alternating the ordinary weight data.
No harmonic-projection code is used here.
"""

import argparse
from collections import Counter
from functools import cache
from itertools import product

from certificate import store_or_compare
from resonance import powers


@cache
def wt(n, a, b):
    W = Counter(tuple(i - j for i, j in zip(u, v)) for u in powers(n, a) for v in powers(n, b))
    if a and b:
        # subtract the full trace subspace, with its multiplicities
        for u in powers(n, a - 1):
            for v in powers(n, b - 1):
                W[tuple(i - j for i, j in zip(u, v))] -= 1
    assert all(x >= 1 for x in W.values())
    return W


def highest(n, a, b, q, lam):
    R = wt(n, q, q)
    # In the Weyl numerator use the product of one irreducible and one character.
    # L has highest weight (a,0,..,-b)
    alpha = (a,) + (0,) * (n - 2) + (-b,)
    total = 0
    from itertools import permutations

    for p in permutations(range(n)):
        u = tuple(x - alpha[p[i]] + p[i] - i for i, x in enumerate(lam))
        if u not in R:
            continue
        total += (-1) ** sum(j < i for t, i in enumerate(p) for j in p[t + 1 :]) * R[u]
    return total


def check(n, p, q):
    d = p - q

    def mult(l):
        return highest(n, p, p, q, l)

    a = mult((1,) + (0,) * (n - 2) + (-1,))
    a0 = mult((2,) + (0,) * (n - 3) + (-1, -1))
    a1 = mult((1, 1) + (0,) * (n - 3) + (-2,))
    assert a == 2 - abs(d) if abs(d) <= 1 else a == 0
    assert a0 == a1 == int(abs(d) <= 1)
    if n >= 4:
        j = mult((2, 1) + (0,) * (n - 4) + (-1, -2))
        assert j == (int(min(p, q) >= 2) * 2 if d == 0 else int(abs(d) == 1))
        return [n, p, q, a, a0, a1, j]
    for s in [1, -1]:
        t = mult((3, -1, -2) if s == 1 else (2, 1, -3))
        P, Q = (p, q) if s == 1 else (q, p)
        pred = sum(0 <= P - Q + 2 - c <= 3 and P >= 1 + c and Q >= 2 - c for c in [0, 1])
        assert t == pred, (s, p, q, t, pred)
    return [n, p, q, a, a0, a1]


def rectangular(p, q):
    d = p - q
    a, b, c = [highest(3, p + 3, p, q, v) for v in [(2, 1, 0), (3, 0, 0), (2, 2, -1)]]
    assert a == int(d in (-1, -2))
    assert b == int(-3 <= d <= 0)
    assert c == int((d == -1 and q >= 2) or d == -2)
    return [p, q, a, b, c]


def verify():
    sizes = [
        check(n, p, q)
        for n, b in [(3, 8), (4, 6), (5, 4), (6, 3)]
        for p, q in product(range(1, b + 1), repeat=2)
    ]
    return dict(
        square=sizes, rectangle=[rectangular(p, q) for p, q in product(range(9), range(1, 9))]
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/covariants.json", verify(), opt.save)
