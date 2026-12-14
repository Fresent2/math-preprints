"""Polynomial verification of the exceptional two-cocycles.
Use factorial differentiation on the two quadrics, with integer numerators.
Clear the denominators of each word before degree-14 interpolation. Substitute
the resulting rational functions in QQ(i,m), with H(i) left free.
"""

import argparse
from collections import defaultdict
from functools import cache
from itertools import product

import sympy as sp
from certificate import store_or_compare
from sympy.polys.fields import field
from table import TABLE

# 0,1,2 x; 3,4,5 u; 6,7,8 y; 9,10,11 v
pts = [(1, 0, 0, 0, 0, 1, *t) for t in [(1, 1, 1, 1, -2, 1), (1, 1, 1, 1, -3, 2)]]
letters = {k: [v] for k, v in zip("abe", [(0, 1, 1), (1, 2, 1), (0, 2, 1)])}
letters.update(h=[(0, 0, 1), (1, 1, -1)], k=[(1, 1, 1), (2, 2, -1)])


# homogeneous weight q -> q+d, q variable belongs to input cochain.
@cache
def op(side, i, j, k):
    # side letter, k is input size of same factor
    if side == "L":
        return [((i, j + 3), (), 1)]
    if side == "f":
        return [((i,), (j,), 1), ((j + 3,), (i + 3,), -1)]
    if side == "g":
        return [((i + 6,), (j + 6,), -1), ((j + 9,), (i + 9,), 1)]
    if side in "lr":
        h = 0 if side == "l" else 6
        a = 2 * k + 1
        return [((i + h,), (j + h,), a), ((j + 3 + h,), (i + 3 + h,), a)] + [
            ((i + h, j + 3 + h), (z + h, z + 3 + h), -2) for z in range(3)
        ]
    if side == "N":
        return [((i + 6, j + 9), (), 1)]
    if side in "RM":
        h = 6 if side == "R" else 0
        # derivative after harmonic projection in y,v
        b = -2 * k
        r = [((), (i + 3 + h, j + h), 2 * k * (2 * k + 1))]
        for s in range(3):
            D = (s + h, s + h + 3)
            if i == j:
                r.append(((), D, b))
            r.extend([((i + h,), D + (j + h,), b), ((j + 3 + h,), D + (i + 3 + h,), b)])
            for t in range(3):
                r.append(((i + h, j + 3 + h), D + (t + h, t + h + 3), 1))
        return r
    if side in "DC":
        c = 0 if side == "D" else 1
        return sum(
            ([((c + h + 1,), (c + h,), 1), ((c + h + 3,), (c + h + 4,), -1)] for h in (0, 6)), []
        )
    raise ValueError(side)


@cache
def terms(F, m):
    # monomial variables F under derivative m. split off all derivatives assigned to F
    if not m or not F:
        return {(F, m): 1}
    s, *z = m
    if s not in F:
        return {(A, (s, *B)): v for (A, B), v in terms(F, tuple(z)).items()}
    out = defaultdict(int)
    for (A, B), v in terms(F, tuple(z)).items():
        out[A, (s, *B)] += v
    i = F.index(s)
    for key, v in terms(F[:i] + F[i + 1 :], tuple(z)).items():
        out[key] += v * F.count(s)
    return dict(out)


@cache
def mon(F, h):
    x = 1
    for i in F:
        x *= pts[h][i]
    return x


@cache
def pol(a, b, m, h):
    # derivative of (xv)^a(uy)^b
    if not m:
        return 1
    i = m[0]
    if i in [0, 1, 2, 9, 10, 11]:
        if not a:
            return 0
        c, A, B, j = a, a - 1, b, (i + 9 if i < 3 else i - 9)
    else:
        if not b:
            return 0
        c, A, B, j = b, a, b - 1, (i + 3 if i < 6 else i - 3)
    out = pts[h][j] * pol(A, B, m[1:], h)
    if j in m[1:]:
        k = m.index(j, 1)
        out += m[1:].count(j) * pol(A, B, m[1:k] + m[k + 1 :], h)
    return out * c


@cache
def fun(q, d, r, m, h):
    if r == 0:
        i, j, f, g, a, b = 0, 6, (4, 11), (5, 10), q - 1, q + d - 1
    else:
        i, j, f, g, a, b = 5, 11, (0, 7), (1, 6), q + d - 1, q - 1
    out = 0
    for tail, sign in [(f, 1), (g, -1)]:
        for (A, w), v in terms((i,) * (1 + d) + (j,) * (1 - d) + tail, m).items():
            if mon(A, h):
                out += sign * mon(A, h) * v * pol(a, b, w, h)
    return out


@cache
def calc(q, d, r, m, h, word):
    if not word:
        return fun(q, d, r, m, h)
    side, let = word[0]
    ws = word[1:]
    k = (
        q + d + sum((c == "L") - (c == "M") for c, _ in ws)
        if side in "LlMf"
        else q + sum((c == "N") - (c == "R") for c, _ in ws)
    )
    out = 0
    for i, j, g in letters[let] if let else [(0, 0, 1)]:
        for F, D, c in op(side, i, j, k):
            for (A, w), v in terms(F, m).items():
                p = mon(A, h)
                if p:
                    out += g * c * v * p * calc(q, d, r, tuple(sorted(w + D)), h, ws)
    return out


@cache
def raw(q, d, r, dr, h, wrd):
    s = 0
    for w, t, g in TABLE[dr]:
        if not w.islower() or int(t[0]) != r:
            continue
        word = ((wrd[0], w[0]), (wrd[1], w[1])) + tuple((c, None) for c in reversed(t[1:]))
        s += g * calc(q, d, r, (), h, word)
    return s


@cache
def up(q, d, r, dr, h):
    s = 0
    for w, t, g in TABLE[dr]:
        if not w.isupper() or int(t[0]) != r:
            continue
        word = tuple(("g", c) for c in w.lower()[::-1]) + tuple((c, None) for c in reversed(t[1:]))
        s += g * calc(q, d, r, (), h, word)
    return s


X = sp.Symbol("q")


def denominator(q, d, word):
    out = 1
    x, y = q + d, q
    for w in word[::-1]:
        k = x if w in "LlMf" else y
        if w in "lr":
            out *= (2 * k + 3) * (2 * k + 1)
        if w in "RM":
            out *= (2 * k) * (2 * k + 1)
        x += (w == "L") - (w == "M")
        y += (w == "N") - (w == "R")
    return out


def fit(f):
    ds = []
    while f:
        ds.append(f[0])
        f = [y - x for x, y in zip(f, f[1:])]
    assert not ds[15] and not ds[16]
    v = 0
    for t in range(14, -1, -1):
        v = ds[t] + (X - 3 - t) * v / (t + 1)
    return sp.Poly(v, X).as_expr()


def build():
    words = list(map("".join, product("LRlrMNf", repeat=2))) + ["G"]
    keys = [
        (d, r, dr, h, w)
        for d, r in [(0, 0), (-1, 0), (-1, 1)]
        for dr in [0, 1]
        for h in [0, 1]
        for w in words
    ]
    values = {k: [] for k in keys}
    for q in range(3, 20):
        for d, r, dr, h, w in keys:
            out = up(q, d, r, dr, h) if w == "G" else raw(q, d, r, dr, h, w)
            values[d, r, dr, h, w].append(out)
        print(q, calc.cache_info(), flush=True)
        for f in (calc, fun, raw, pol, up):
            f.cache_clear()
    rows = []
    for (d, r, dr, h, w), v in values.items():
        if any(v):
            rows.append([d, r, dr, h, w, str(sp.factor(fit(v) / denominator(X, d, w)))])
    assert len(rows) == 584
    return rows


def chain(i):
    return i * (i + 1) * (i + 3) * (2 * i + 5) / (i + 2) / (2 * i + 3)


def weight(i, m):
    return -4 * (i - 1) * (i + 2) * (m - i + 1) * (m + i + 2) / (2 * i + 1) / (2 * i + 2)


def inputs(m, i, k, z, A, B, X):
    U = -3 * (2 * m + 3 + 2 * k) / 2
    V = 3 * (2 * m + 3) / 2
    R = U - V
    S = U + V
    a = A + B
    b = 4 * A + B

    def P(j):
        return (
            a * (R**2 - 9 * z**2) * (2 * j + 1) / 18 / j / (j + 1)
            - 2 * a * R**2 / 9 / (2 * j + 1)
            - b * R * S / 12 / (2 * j + 1) ** 2
        )

    def F(j):
        return (
            a * (R + 3 * z) / 6 / (j + 2)
            - b * R / 12 / (2 * j + 3)
            - b * R / 12 / (2 * j + 1)
            + a * (R - 3 * z) / 6 / j
        )

    H = {0: X}
    D = {0: i * 0 + 1}
    for t in range(2):
        H[t + 1] = H[t] - F(i + t)
        H[-t - 1] = H[-t] + F(i - t - 1)
        D[t + 1] = D[t] / chain(i + t)
        D[-t - 1] = D[-t] * chain(i - t - 1)
    w = {}
    for j in range(-2, 3):
        q = i + j
        w[j, 0, 0] = D[j] * (A + B * (q + 1) ** 2)
        G = (P(q) - P(m + 1) - z * H[j]) / R
        h = q * (q - 1) * (q + 2) * (2 * q + 3) / (q + 1)
        for r in [0, 1]:
            w[j, -1, r] = D[j] * h * (H[j] + (-1) ** r * (2 * q + 1) * G) / 2
    return U, V, w


def records(names):
    # row target index is i+e, source i
    for d, r, dr, h, w, raw in names:
        j = w.count("R") - w.count("N")
        e = j + d + w.count("L") - w.count("M")
        if abs(e) > 2:
            continue
        yield e, dr, h, j, d, r, w, raw


def effect(i, m, k, U, V, z, j, d, w):
    x, y = i + j + d, i + j
    v = 1
    for t in reversed(w):
        if t == "L":
            x += 1
        if t == "M":
            v *= weight(x, m + k)
            x -= 1
        if t == "R":
            v *= -1
            y -= 1
        if t == "N":
            v *= -weight(y + 1, m)
            y += 1
        if t == "l":
            v *= U
        if t == "r":
            v *= -V
        if t == "f":
            v *= z
    return v


R, i, m = field("i,m", sp.QQ)


def data(rows):
    out = []
    for e, dr, h, j, d, r, w, x in records(rows):
        a = R.from_expr(sp.sympify(x).subs("q", i.as_expr() + j))
        out.append((e, dr, h, j, d, r, w, a))
    return out


def test(D, k, z, A, B, X):
    U, V, W = inputs(m, i, k, z, A, B, X)

    @cache
    def factor(j, d, w):
        return effect(i, m, k, U, V, z, j, d, w)

    out = defaultdict(int)
    for e, dr, h, j, d, r, w, a in D:
        out[e, dr, h] += W[j, d, r] * factor(j, d, w) * a
    return {x: t for x, t in out.items() if t}


def verify():
    rows = build()
    D = data(rows)
    assert len(D) == 568
    assert len({(e, r, h) for e, r, h, *_ in D}) == 20
    # Check all upper-boundary terms past the end of the shorter ladder.
    a = inputs(m, m + 1, 1, 0, (m + 2) ** 2, -1, 0)[2]
    assert not a[0, 0, 0]
    assert all(not a[j, -1, r] for j in [0, 1] for r in [0, 1])
    cases = []
    for k, z in [(1, 0), (0, 1), (0, -1)]:
        for A, B, H in (
            [((m + 2) ** 2, -1, 0), (m * 0, 0, 1)]
            if k
            else [(m * 0 + 1, 0, 0), (m * 0, 1, 0), (m * 0, 0, 1)]
        ):
            res = test(D, k, z, A, B, H)
            print((k, z, A, B, H), len(res), flush=True)
            assert not res
            cases.append(dict(offset=k, z=z, A=str(A), B=B, H=H, rows=20, nonzero=0))
    return dict(
        numerator_degree_bound=14,
        sample=list(range(3, 20)),
        raw=rows,
        retained=len(D),
        instances=cases,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/grid.json", verify(), opt.save)
