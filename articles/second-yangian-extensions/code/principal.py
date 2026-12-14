"""Independent Weyl-character checks of the principal trace and current energy.
No Yangian matrices, bases or syzygies are used to obtain the dimensions of C^q.
"""

import argparse
import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

import sympy as sp
from certificate import store_or_compare

ROOT = Path(__file__).resolve().parents[1]


def shifts(n):
    # Terms of the Weyl denominator, recorded as rho-w rho.
    for v in permutations(range(n)):
        inv = sum(y < x for i, x in enumerate(v) for y in v[i + 1 :])
        yield tuple(x - i for i, x in enumerate(v)), (-1) ** inv


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def positive(lam):
    return all(a >= b for a, b in zip(lam, lam[1:]))


def result(lam):
    n = len(lam)
    assert positive(lam)
    w = [a - i for i, a in enumerate(lam)]
    if len({x % n for x in w}) != n:
        return None
    v = [x % n for x in w]
    perm = [(i - x) % n for i, x in enumerate(lam)]
    sign = (-1) ** sum(y < x for i, x in enumerate(perm) for y in perm[i + 1 :])
    r = {(i, j): (w[i] - w[j]) // n for i, j in combinations(range(n), 2)}
    assert all(r[i, j] + r[j, k] - r[i, k] in (-1, 0) for i, j, k in combinations(range(n), 3))
    assert (
        tuple(sum(r.get((i, j), 0) - r.get((j, i), 0) for j in range(n)) for i in range(n)) == lam
    )
    length = sum(r.values())
    energy = sum(x * (x + 1) // 2 for x in r.values())
    assert 2 * n * energy == sum(x * (x + n - 1 - 2 * i) for i, x in enumerate(lam))
    assert sign == (-1) ** length
    return dict(q=length, D=energy, r=list(r.values()), residues=v)


def triangle(n, width):
    pairs = list(combinations(range(n), 2))
    seen = 0
    zeros = 0
    for entries in product(range(-width, width + 1), repeat=len(pairs)):
        r = dict(zip(pairs, entries, strict=True))
        lam = tuple(sum(r.get((i, j), 0) - r.get((j, i), 0) for j in range(n)) for i in range(n))
        left = n * sum(x * x + abs(x) for x in entries) - sum(
            x * (x + n - 1 - 2 * i) for i, x in enumerate(lam)
        )
        tau = [r[i, j] + r[j, k] - r[i, k] for i, j, k in combinations(range(n), 3)]
        right = sum(t * (t + 1) for t in tau) + 2 * n * sum(max(0, -x) for x in entries)
        assert right == left >= 0
        if left == 0 and positive(lam):
            assert result(lam)["r"] == list(entries)
            zeros += 1
        seen += 1
    return dict(n=n, width=width, assignments=seen, dominant_equalities=zeros)


def exterior(n, maxD):
    z = (0,) * n
    roots = [
        tuple(int(i == k) - int(j == k) for k in range(n)) for i, j in permutations(range(n), 2)
    ] + [z] * (n - 1)
    F = [Counter() for _ in range(maxD + 1)]
    F[0][z, 0] = 1
    for t in range(1, maxD + 1):
        for w in roots:
            for d in range(maxD - t, -1, -1):
                for (u, q), v in F[d].items():
                    F[d + t][plus(u, w), q + 1] += v
    witness = []
    for d, B in enumerate(F):
        for (w, q), v in B.items():
            if positive(w) and 2 * n * d == sum(x * (x + n - 1 - 2 * i) for i, x in enumerate(w)):
                assert v == 1
                r = result(w)
                assert r["q"] == q and r["D"] == d
                witness.append(dict(weight=w, **r))
    # Compare the Euler series of the entire exterior space against its
    # predicted harmonic coefficients by Weyl inversion.
    alt = Counter()
    for d, B in enumerate(F):
        for (w, q), v in B.items():
            alt[d, w] += (-1) ** q * v
    weyl = list(shifts(n))
    for d, w in alt:
        if positive(w):
            c = sum(e * alt[d, plus(w, a)] for a, e in weyl)
            u = result(w)
            assert c == ((-1) ** u["q"] if u and u["D"] == d else 0)
    return dict(n=n, through=maxD, monomials=sum(sum(q.values()) for q in F), harmonic=witness)


def weights3():
    unit = lambda i: tuple(int(i == j) for j in range(3))

    def diff(x, y):
        return tuple(a - b for a, b in zip(x, y))

    O = [(0, 0, 0)]
    A = [diff(unit(i), unit(j)) for i, j in permutations(range(3), 2)] + O * 2
    C = [(a - 1, b - 1, 2 - a - b) for a in range(4) for b in range(4 - a)]
    dual = [diff(O[0], w) for w in C]
    E = [(a, b, 2 - a - b) for a in range(3) for b in range(3 - a)]
    D = [diff(a, b) for a, b in product(E, repeat=2)]
    D.remove(O[0])
    assert [len(x) for x in [A, O, C, dual, D]] == [8, 1, 10, 10, 35]
    return [A, O, C, dual, D]


def five():
    classes = weights3()
    x = sp.Symbol("x")
    trace = []
    for a in classes:
        q = sp.rem(sum(x ** ((w[0] - w[2]) % 3) for w in a), x * x + x + 1, x)
        trace.append(int(q))
    assert trace == [-1, 1, 1, 1, -1]
    ref = json.loads((ROOT / "data" / "higher.json").read_text("utf8"))
    samples = {}
    for i, k in product(range(5), repeat=2):
        W = Counter(tuple(a - b for a, b in zip(u, v)) for u in classes[i] for v in classes[k])
        chain = Counter()
        for w in W:
            if positive(w):
                mult = sum(s * W[plus(w, b)] for b, s in shifts(3))
                assert mult >= 0
                z = result(w)
                if z and mult:
                    chain[z["q"]] += mult
        ix = f"{i},{k}"
        C = ref["blocks"][ix]["C"]
        assert [chain[j] for j in range(6)] == C and max(chain, default=-1) < 6
        data = [a[i][k] for a in ref["relative_dimensions"]]
        for y in (C, data):
            assert sum((-1) ** j * h for j, h in enumerate(y)) == trace[i] * trace[k]
        samples[ix] = dict(C=C, finite=data, euler=trace[i] * trace[k])
    return dict(
        traces=trace,
        blocks=samples,
        absolute_total=4 * sum(ref["totals"]),
        finite_total=sum(ref["totals"]),
    )


def symmetric():
    checked = 0
    cases = []
    for n in range(2, 11):
        for u in range(6 * n + 1):
            lam = (u,) + (0,) * (n - 2) + (-u,)
            v = result(lam)
            i, j = divmod(u, n)
            if j not in (0, 1):
                assert v is None
            else:
                assert v["q"] == 2 * i * (n - 1) + j
                assert v["D"] == n * i * i + (n - 1) * i + j * (2 * i + 1)
            if j:
                continue
            for h in [(i * (n - 1),) + (-i,) * (n - 1), (i,) * (n - 1) + (-i * (n - 1),)]:
                assert result(h)["q"] == i * (n - 1)
            loc = {-u}
            while True:
                prev = loc.copy()
                for a in prev:
                    loc.add(-a)
                    if a != -u:
                        loc.add(n - a)
                if loc == prev:
                    break
                assert len(loc) <= 2 * i + 1
            assert loc == set(range(-u, u + 1, n))
            if n in (2, 3, 4) and i <= 3:
                cases.append(dict(n=n, ell=i, r=u, q=v["q"], D=v["D"], roots=sorted(loc)))
            checked += 1
    return dict(reflection_examples=cases, root_sets=checked)


def generate():
    return dict(
        five=five(),
        symmetric=symmetric(),
        triangle=[triangle(n, w) for n, w in [(2, 4), (3, 5), (4, 2), (5, 1)]],
        exterior=[exterior(n, d) for n, d in [(2, 15), (3, 10), (4, 7), (5, 5), (6, 4)]],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/principal.json", generate(), opt.save)
