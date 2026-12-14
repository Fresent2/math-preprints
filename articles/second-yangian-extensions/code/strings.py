"""Symmetric powers. Independent tests via the Koszul recurrence, the affine
residue rule, scalar difference equations and the duality in rank one.
Coordinates: target F_k(delta), second factor F_m(0) (same sign) or
F_m(0)^* (opposite). Argument of each mixed pair is target minus source.
"""

import argparse
from collections import Counter
from functools import cache

from certificate import store_or_compare
from principal import result


def parity(t):
    return 1 - 2 * (t % 2)


@cache
def koszul(n, k):
    # degree zero and degree one in the polynomial algebra on all V_i(b)
    if not k:
        return 1, {}
    c = 0
    g = Counter()
    for j in range(1, min(k, n) + 1):
        c0, g0 = koszul(n, k - j)
        if j == n:
            c += c0 * parity(j - 1)
            for p, t in g0.items():
                g[p] += t * parity(j - 1)
        else:
            g[j, 1 - k] += parity(j - 1) * c0
    s, r = divmod(k, n)
    assert c == (parity(s * (n - 1)) if r == 0 else 0)
    g = {p: v for p, v in g.items() if v}
    assert g == (
        {(r, 1 - r - n * a): parity(s * (n - 1) + r - 1) for a in range(s + 1)} if r else {}
    )
    return c, g


def pairing(n, k, m, positive):
    _, g = koszul(n, k)
    _, f = koszul(n, m)
    D = Counter()
    for (a, u), x in g.items():
        for (b, v), y in f.items():
            if positive:
                b, v = n - b, v + b - n
            if b == a:
                D[v - u] += x * y
    return D


@cache
def affine(lam):
    t = result(lam)
    return None if not t else (t["q"], t["D"])


def test(n, k, m, positive):
    assert k >= m
    s, r = divmod(k + (m if positive else -m), n)
    if r:
        assert not pairing(n, k, m, positive)
        return None
    terms = {}
    for ell in range(m + 1):
        v = [-s] * n
        v[0] += k + m - ell if positive else k - m + ell
        if positive:
            v[1] += ell
        else:
            v[-1] -= ell
        data = affine(tuple(v))
        i, j = divmod(ell, n)
        if j > 1:
            assert data is None
            continue
        assert data is not None, (n, k, m, positive, s, ell, v)
        q, d = data
        assert q == ((n - 1) * s - 2 * i - j if positive else (n - 1) * (s + 2 * i) + j)
        terms[ell] = [q, d]
    blocks = []
    lengths = Counter()
    unpaired = set(terms)

    def pair(a, b, zeroes, poles, predicted):
        q, d = terms[a]
        Q, D = terms[b]
        assert q + 1 == Q
        unpaired.remove(a)
        unpaired.remove(b)
        # If A p^t = B p, then the monic divisor p is recovered successively from
        # div p(delta-n) - div p(delta) = div B - div A.
        order = Counter()
        cur = 0
        for x in range(-k - m - 2 * n, k + m + 2 * n + 1):
            cur = order[x - n] + zeroes.count(x) - poles.count(x)
            assert cur in (0, 1)
            if cur:
                order[x] = cur
        assert set(order) == set(predicted)
        assert sum(order.values()) == D - d
        for x in order:
            lengths[x] += parity(q)
        blocks.append(dict(edge=[a, b], degree=q, energy_gap=D - d, roots=sorted(order)))

    if not positive:
        for i in range(1 + (m - 1) // n):
            l = i * n
            pair(l, l + 1, [-l], [n + n * s + l], list(range(-l, n * s + l + 1, n)))
    elif m % n:
        for i in range(1 + m // n):
            l = i * n
            pair(l + 1, l, [-m + l], [k - l], list(range(-m + l, k - l, n)))
    else:
        for i in range(1, 1 + m // n):
            a, b = n * i, n * (i - 1) + 1
            zeroes = [-m + l for l in range(b, a)]
            poles = [k - l for l in range(b, a)]
            roots = [v + j * n for v in zeroes for j in range(s - 2 * i + 1)]
            pair(a, b, zeroes, poles, roots)
    if m % n:
        assert not unpaired
        assert lengths == pairing(n, k, m, positive), (
            n,
            k,
            m,
            positive,
            lengths,
            pairing(n, k, m, positive),
        )
    else:
        assert unpaired == {0 if positive else m}
        q, d = terms[next(iter(unpaired))]
        assert q == (n - 1) * ((k + m) // n)
        assert not pairing(n, k, m, positive)
        assert all(parity(q) * t > 0 for t in lengths.values())
    return dict(
        n=n,
        k=k,
        m=m,
        positive=positive,
        pairs=blocks,
        survivor=[terms[j][0] for j in unpaired],
        determinant=dict(sorted(lengths.items())),
    )


def check_intervals(n, k, m, B):
    # mixed orientation with k>=m, k=m mod n
    r = m % n
    v, u = k // n, m // n
    counts = v + int(r != 0), u + int(r != 0)
    for delta in range(-u - 2, v + 3):
        a = {delta - j for j in range(counts[0])}
        b = {-j for j in range(counts[1])}
        size = len(a & b)
        actual = {p["degree"] for p in B["pairs"] if n * delta in p["roots"]}
        predicted = {
            (n - 1) * (v + u - 2 * d)
            for d in range(u + 1)
            if (d + 1 <= size if r else 0 < d <= size)
        }
        assert actual == predicted
        assert B["survivor"] == ([] if r else [(v + u) * (n - 1)])


def verify():
    examples = []
    total = pairs = other = 0
    for n in range(2, 10):
        for k in range(5 * n + 1):
            for m in range(k + 1):
                for pos in [False, True]:
                    v = test(n, k, m, pos)
                    if v is None:
                        other += 1
                        continue
                    if not pos:
                        check_intervals(n, k, m, v)
                    if n == 2 and pos:
                        u = test(n, k, m, False)
                        assert u["survivor"] == v["survivor"]
                        assert {j - 1: r for j, r in u["determinant"].items()} == v["determinant"]
                    total += 1
                    pairs += len(v["pairs"])
                    if n in (2, 3, 4) and k in (n, 2 * n, 2 * n + 1) and m >= n - 1:
                        examples.append(v)
    return dict(noncongruent=other, congruent=total, pairs=pairs, examples=examples)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/strings.json", verify(), opt.save)
