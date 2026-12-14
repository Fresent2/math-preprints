"""Highest minors in the rank-three case for arbitrary source and target centres.
Direct formal differentiation on two copies of the minimal nilpotent orbit.
"""

import argparse
from collections import defaultdict
from functools import cache
from itertools import product

import sympy as sp
from certificate import store_or_compare
from table import TABLE


def Q(a, b):
    return sp.sympify(a) / b


# 0,1,2 x; 3,4,5 u; 6,7,8 y; 9,10,11 v
pts = [
    (1, 0, 0, 0, 0, 1, *t) for t in [(0, 1, 1, 1, -1, 1), (1, 1, 1, 1, -1, 0), (1, 2, 1, 1, -2, 3)]
]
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
        a = Q(1, 2 * k + 3)
        return [((i + h,), (j + h,), a), ((j + 3 + h,), (i + 3 + h,), a)] + [
            ((i + h, j + 3 + h), (z + h, z + 3 + h), -2 * a / (2 * k + 1)) for z in range(3)
        ]
    if side == "N":
        return [((i + 6, j + 9), (), 1)]
    if side in "RM":
        h = 6 if side == "R" else 0
        # derivative after harmonic projection in y,v
        b = Q(-1, 2 * k + 1)
        r = [((), (i + 3 + h, j + h), 1)]
        for s in range(3):
            D = (s + h, s + h + 3)
            if i == j:
                r.append(((), D, b))
            r.extend([((i + h,), D + (j + h,), b), ((j + 3 + h,), D + (i + 3 + h,), b)])
            for t in range(3):
                r.append(((i + h, j + 3 + h), D + (t + h, t + h + 3), -b / (2 * k)))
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


def W(q, m):
    return Q(-4 * (q - 1) * (q + 2) * (m - q + 1) * (m + q + 2), (2 * q + 1) * (2 * q + 2))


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


def allw(q, d, r, p, k, dr, h, m, Z=0, dK=0):
    outs = 0
    if p - q - d == 0 and k == q:
        outs = up(q, d, r, dr, h)
    for wrd in product("LRlrMNf", repeat=2):
        if wrd.count("L") - wrd.count("M") != p - q - d or wrd.count("N") - wrd.count("R") != k - q:
            continue
        x, y = q + d, q
        c = 1
        for w in reversed(wrd):
            if w == "M":
                c *= W(x, m + dK)
                x -= 1
            if w == "N":
                c *= -W(y + 1, m)
                y += 1
            if w == "L":
                if x == m + dK:
                    c = 0
                x += 1
            if w == "R":
                if y == 1:
                    c = 0
                c *= -1
                y -= 1
            if w == "l":
                c *= U
            if w == "r":
                c *= -V
            if w == "f":
                c *= Z
        if c:
            outs += c * raw(q, d, r, dr, h, wrd)
    return outs


U, V, z, m = sp.symbols("U V z m")


def stair(m):
    L = [(m, -1, r) for r in [0, 1]] + [(m, 0, r) for r in [0, 1]]
    return sp.Matrix(
        [
            [sp.factor(allw(q, d, r, m + 1, m, dr, h, m, z, 1)) for q, d, r in L]
            for h in [0, 1]
            for dr in [0, 1]
        ]
    )


def pivot(m):
    L = [(q, -1, r) for q in [m - 1, m] for r in [0, 1]] + [(m, 0, r) for r in [0, 1]]
    return sp.Matrix(
        [
            [sp.factor(allw(q, d, r, m, k, dr, h, m, z, 0)) for q, d, r in L]
            for k in [m - 1, m]
            for h in [0, 1]
            for dr in [0, 1]
        ]
    )


def piv(m, small=False):
    L = [(q, -1, r) for q in [m - 1, m] if (not small or q == m) for r in [0, 1]] + [(m, 0, 0)]
    A = sp.Matrix(
        [
            [
                sp.sympify(allw(q, d, r, m, k, dr, h, m)).subs(
                    {U: 3 * (2 * m + 3) / sp.S(2), V: 3 * (2 * m + 3) / sp.S(2)}
                )
                for q, d, r in L
            ]
            for k, h, dr in (
                [(m - 1, h, dr) for h in [0, 1] for dr in [0, 1] if not small or h != dr]
                + [(m, 0, 1)]
            )
        ]
    )
    return A


def selftest():
    m = sp.Symbol("m")
    T = piv(m).applyfunc(sp.factor)
    print(T, flush=True)
    f = sp.factor(T.det(method="domain-ge"))
    assert sp.cancel(f - 294912 * (m - 1) ** 2 * (2 * m - 1) * (2 * m + 3) / (2 * m + 1)) == 0
    S = piv(2, True)
    assert S == T.subs(m, 2).extract([1, 2, 4], [2, 3, 4])
    assert S.det() == -sp.Rational(172032, 5)
    q = sp.Symbol("q")
    g = sp.Matrix([[raw(q, -1, r, dr, 0, "LL") for r in [0, 1]] for dr in [0, 1]])
    e = raw(q, 0, 0, 0, 0, "LL")
    assert e == 2 and g == sp.Matrix([[0, -6], [-2, 4]])
    for t in range(3, 8):
        assert T.subs(m, t) == piv(t)

    def show(A):
        return [list(map(str, x)) for x in A.tolist()]

    return dict(
        symbolic_matrix=show(T),
        det=str(f),
        small=show(S),
        small_det=str(S.det()),
        left_pair=show(g),
        left_single=int(e),
    )


def show(A):
    return [list(map(str, x)) for x in A.tolist()]


def verify():
    out = selftest()
    E = stair(m)
    perp = sp.Matrix.vstack(*[v.T for v in E[:, :2].T.nullspace()])
    J = (perp * E[:, 2:3]).applyfunc(sp.factor)
    t = U / (2 * m + 5) + V / (2 * m + 3)
    assert sp.cancel(J[0] - 8 * (t - (2 * m + 1) * z)) == 0
    assert sp.cancel(J[1] + 8 * (3 * t - (2 * m + 1) * z)) == 0
    S = stair(1).extract([1, 2], [2])
    assert (S - E.subs(m, 1).extract([1, 2], [2])).applyfunc(sp.cancel).is_zero_matrix
    out.update(adjacent=show(E), project=show(perp), residues=show(J), adjacent_one=show(S))
    P = pivot(m)
    F = P[:4, :4]
    assert sp.cancel(F.det(method="domain-ge") - 9216 * (2 * m - 1) / (2 * m + 1)) == 0
    Q = P[4:, :4]
    A = P[4:, 4:5] - Q * F.inv() * P[:4, 4:5]
    small = pivot(2).extract([1, 2, 5, 6], [2, 3, 4])
    assert (
        (small - P.subs(m, 2).extract([1, 2, 5, 6], [2, 3, 4])).applyfunc(sp.cancel).is_zero_matrix
    )
    assert small[:2, :2].det() != 0
    R = sp.factor(2 * (m - 1) ** 2 * (2 * m + 3) / (2 * m + 1))
    checks = []
    for s in (1, -1):
        sub = {U: 3 * (2 * m + 3) / 2, V: s * 3 * (2 * m + 3) / 2}
        X = A.subs(sub).applyfunc(sp.factor)
        f = (
            (m + 2) * (z**2 - 1)
            if s == -1
            else (m + 2) * z**2 - 6 * (m * m + m + 2) * z + 16 * (2 * m + 1)
        )
        assert X[0] == X[3] == 0
        assert sp.cancel(X[1] - R * f) == 0 and sp.cancel(X[2] + R * f.subs(z, -z)) == 0
        W = small.subs(sub).subs(m, 2)
        assert all(
            sp.cancel(a) == 0
            for a in W[2:, 2:] - W[2:, :2] * W[:2, :2].inv() * W[:2, 2:] - X[1:3, :].subs(m, 2)
        )
        checks.append(dict(source_sign=s, schur=show(X)))
    out.update(equal=show(P), equal_two=show(small), checks=checks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/orbit.json", verify(), opt.save)
