"""Direct checks for the current-algebra homotopy and exterior minimum.
Independent of the stored Yangian matrices and of the table of identities.
"""

from fractions import Fraction
from functools import cache
from itertools import product

from identities import ALPH, W, struct
from linear import accum, add, comb, inc

# Coefficients of the basis tensor dual under tr(xy)
dual = [(a, b, 1) for a, b in zip("abcdef", "dcbafe")] + [
    (a, b, Fraction(2 if a == b else 1, 3)) for a, b in product("hk", repeat=2)
]


def ordered(z):
    if len(set(z)) != len(z):
        return {}, 0
    return tuple(sorted(z)), (-1) ** sum(
        i < j and a > b for i, a in enumerate(z) for j, b in enumerate(z)
    )


def wedge(out, t, z):
    label, c = ordered(z)
    if c:
        inc(out, label, c * t)


@cache
def bound(w):
    out = {}
    for i, (r, x) in enumerate(w):
        for j, (s, y) in enumerate(w):
            if i >= j:
                continue
            for h, c in struct(x, y).items():
                wedge(
                    out, (-1) ** (i + j - 1) * c, ((r + s, h),) + w[:i] + w[i + 1 : j] + w[j + 1 :]
                )
    return out


@cache
def split(w):
    out = {}
    for i, (p, x) in enumerate(w):
        for r in range(1, p):
            for a, b, c in dual:
                for h, d in struct(x, a).items():
                    wedge(
                        out,
                        (-1) ** i * Fraction(c, 2) * d,
                        w[:i] + ((r, h), (p - r, b)) + w[i + 1 :],
                    )
    return out


@cache
def adjoint(x, w):
    out = {}
    for i, (r, y) in enumerate(w):
        for h, c in struct(x, y).items():
            wedge(out, c, w[:i] + ((r, h),) + w[i + 1 :])
    return out


def apply(func, X):
    return comb([func(w) for w in X], X.values())


def check(w):
    q = add(apply(bound, split(w)), apply(split, bound(w)))
    r = {w: 3 * sum(t for t, x in w)}
    for a, b, c in dual:
        accum(r, -Fraction(c, 2), apply(lambda v: adjoint(a, v), adjoint(b, w)))
    assert q == r
    assert not apply(bound, bound(w))
    return len(q)


def character(bound=9):
    """Count every exterior monomial of energy <= bound, including both zero weights."""
    a = {(0, 0, 0, 0): 1}
    for t in range(1, bound + 1):
        for x, y in W.values():
            for (d, n, p, q), m in list(a.items()):
                if d + t <= bound:
                    inc(a, (d + t, n + 1, p + x, q + y), m)
    return a


def run():
    from identities import basis_3
    from linear import mul

    matrices = basis_3()
    for a in ALPH:
        g = comb([matrices[b] for u, b, c in dual if u == a], [c for u, b, c in dual if u == a])
        for b in ALPH:
            f = mul(g, matrices[b])
            assert sum(f.get((j, j), 0) for j in range(3)) == int(a == b)
    w = [(r, x) for r in range(1, 5) for x in ALPH]
    size = [check((x,)) for x in w] + [check((x, y)) for x in w for y in w if x < y]
    # A few triples at energies above the working range.
    for a, b, c in product("abce", repeat=3):
        check(((2, a), (3, b), (5, c)))
    F = character(9)
    records = []
    for a in range(19):
        for b in range(19 - a):
            z = a * a + a * b + b * b + 3 * (a + b)
            if z > 81 or (a - b) % 3 or z % 9:
                continue
            assert a % 3 == b % 3 != 2
            i, j, t = a // 3, b // 3, a % 3
            p, q = 2 * i + j + t, i + 2 * j + t
            N = 2 * (i + j) + t
            D = z // 9
            v = tuple(
                sorted((r, x) for x, n in zip("abe", (i, j, i + j + t)) for r in range(1, n + 1))
            )
            assert (len(v), sum(u[0] for u in v)) == (N, D)
            assert not adjoint("a", v) and not adjoint("b", v)
            assert not bound(v) and not split(v)
            occurrences = [
                (d, n, m) for (d, n, x, y), m in F.items() if d <= D and (x, y) == (p, q)
            ]
            assert occurrences == [(D, N, 1)]
            records.append([a, b, D, N])
    assert len(records) == 12
    return dict(
        powers=sorted(records, key=lambda x: (x[3], x[0])),
        monomials=sum(F.values()),
        checked_one_and_two=len(size),
        checked_three=64,
        max_energy=9,
    )


if __name__ == "__main__":
    print(run())
