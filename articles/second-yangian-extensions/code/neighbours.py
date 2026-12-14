"""Rectangular harmonic arrows, the detecting functional and the products
through a common simple neighbour. All parameters are symbolic.
"""

import argparse
from functools import cache
from itertools import product

from certificate import store_or_compare
from orbit import terms

pts = [(1, 0, 0, 0, 0, 1, *t) for t in [(1, 1, 1, 1, -2, 1), (2, 1, 1, 1, -5, 3)]]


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


import sympy as sp


def Q(a, b):
    return sp.sympify(a) / b


# 0,1,2 x; 3,4,5 u; 6,7,8 y; 9,10,11 v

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
def fun(q, d, r, m, h):
    i, j = letters[r][0][:2]
    a, b = q, q + d
    t, w = (j + 1) % 3, (j + 2) % 3
    f, g = (t, 6 + w), (w, 6 + t)
    pref = i if d == -1 else i + 6
    out = 0
    for tail, sign in [(f, 1), (g, -1)]:
        for (A, w), v in terms((pref,) + tail, m).items():
            if mon(A, h):
                out += sign * mon(A, h) * v * pol(a, b, w, h)
    return out


@cache
def singlet(q, d, r, m, h):
    (letter, flag) = r
    i, j = letters[letter][0][:2]
    a, b = q + d - 1 + flag, q - flag
    f = (i + 6 * flag, 3 + j + 6 * (1 - d - flag))
    out = 0
    for tail, sign in [(f, 1)]:
        for (A, w), v in terms(tail, m).items():
            if mon(A, h):
                out += sign * mon(A, h) * v * pol(a, b, w, h)
    return out


@cache
def calc(q, d, r, m, h, word):
    if not word:
        return (singlet if isinstance(r, tuple) else fun)(q, d, r, m, h)
    side, let = word[0]
    ws = word[1:]
    k = (
        (sp.Rational(3, 2) if (side in "LlMf" and not isinstance(r, tuple)) else 0)
        + q
        + d
        + sum((c == "L") - (c == "M") for c, _ in ws)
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


q, U, V, z, M, N = sp.symbols("q U V z M N")


def one(q, d, c, dr, h):
    l, r = ("a", "e") if dr == 0 else ("e", "b")
    return sp.factor(calc(q, d, r, (), h, ((c, l),)) - calc(q, d, l, (), h, ((c, r),)))


@cache
def arrow(q, d, c):
    return sp.Matrix([one(q, d, c, dr, h) for h in range(2) for dr in [0, 1]])


def cols(q, d, flag, c):
    return sp.Matrix(
        [
            sp.factor(
                calc(q, d, (r, flag), (), 0, ((c, l),)) - calc(q, d, (l, flag), (), 0, ((c, r),))
            )
            for l, r in [("a", "e"), ("e", "b")]
        ]
    )


p, j, m = sp.symbols("p j m")
# division by (p+3)! p!, V1=1
z2, z3 = sp.symbols("x y")
z = [1, z2, z3]
D = [0, z3 - 1, 1 - z2]
a, e, b = (0, 1), (0, 2), (1, 2)


@cache
def cup(dt, ds, t, l):
    i, r = t
    k, h = l
    q = p + ds

    # dt,ds sizes 1 or 2. T=z1^t * (-z1 or z2)*z_j when dt=1.
    # S=(1-2 z2+z3)^q *D_h*(z_k or y_k)
    def coeff(A, B, low=False):
        J = 3 - int(low)
        H = D[h] * (z[k] if ds == 1 and not low else 1)
        g = 0
        for (c, d), v in sp.Poly(H, z2, z3).terms():
            if c <= A and d <= B:
                g += (
                    v
                    * sp.ff(q, A + B - c - d)
                    / sp.factorial(A - c)
                    / sp.factorial(B - d)
                    * (-2) ** (A - c)
                )
        return g * sp.factorial(A) * sp.factorial(B) / sp.ff(p + J, A + B)

    def first(low=False):
        f = [z2, -1][i]
        if dt == 1 and not low:
            f *= z[r]
        elif r != 2:
            return 0
        return sum(v * coeff(c, d, low) for (c, d), v in sp.Poly(f, z2, z3).terms())

    g = first()
    if dt == ds == 1:
        g -= p / (2 * p + 4) * first(True) / (p + 3)
    return sp.factor(g)


def pair(dt, ds):
    return sp.Matrix(
        [
            sp.factor((cup(dt, ds, i, r) - cup(dt, ds, r, i)) / u)
            for i, r, u in [(a, e, 2), (e, b, 1)]
        ]
    )


def zeros(M):
    assert all(sp.cancel(t) == 0 for t in M), M


def show(x):
    return [str(t) for t in x]


def step(q, m):
    return -4 * (q - 1) * (q + 2) * (m - q + 1) * (m + q + 2) / (2 * q + 1) / (2 * q + 2)


def rect(q, r):
    return -4 * (q + 2) ** 2 * (r - q + 1) * (r + q + 5) / (2 * q + 4) / (2 * q + 5)


def test_arrows():
    out = {}
    H = 3 * (2 * m + 3) / 2
    T = sp.Symbol("T")

    def value(q):
        return -(q - 1) * (H / 3 + (2 * q + 1) * T)

    def diagonal(q, d):
        return T * arrow(q, d, "f") - H * arrow(q, d, "r")

    a = arrow(q, -1, "L") - arrow(q + 1, -1, "R") / (q + 1) / (q + 2)
    zeros(a)
    b = (
        diagonal(q, -1)
        + value(q) * arrow(q, -2, "L")
        - value(q + 1) * arrow(q + 1, -2, "R") / (q + 1) / (q + 2)
    )
    zeros(b)
    for n in [1, 2]:
        r = m - n
        t = sp.Rational(2 * n - 3, 2)
        c = (
            rect(q - 1, r) * arrow(q, -1, "M")
            - step(q, m) * q * (q + 1) * arrow(q - 1, -1, "N")
            + value(q) * diagonal(q, -2)
        )
        d = rect(q - 2, r) * value(q) * arrow(q, -2, "M") - step(q, m) * q * (q + 1) * value(
            q - 1
        ) * arrow(q - 1, -2, "N")
        zeros(c.subs(T, t))
        zeros(d.subs(T, t))
        if n == 1:
            assert sp.cancel(value(m + 1).subs(T, t)) == 0
        else:
            first = sp.Poly(sp.cancel(c[0].subs(q, 2)), T)
            second = sp.Poly(sp.cancel(c[1].subs(q, 2)), T)
            g = sp.resultant(
                first.exquo(sp.Poly(T - t, T)).as_expr(),
                second.exquo(sp.Poly(T - t, T)).as_expr(),
                T,
            )
            assert sp.cancel(g - 480 * (2 * m + 3) / 7) == 0
        out[n] = dict(
            q_minus_2=show(c.applyfunc(sp.factor)), q_minus_3=show(d.applyfunc(sp.factor))
        )
    return out


def functional():
    R = sp.diag(sp.Rational(1, 2), 1)
    k = sp.Symbol("k")
    L = sp.Matrix([[(U - V) / (2 * q + 3) - k, -(U - V) / (2 * q + 3) - k]])
    dif = sp.Matrix([[1, -1]])
    rise = sp.Matrix.hstack(*(R * cols(q, 0, f, "L") for f in [0, 1]))
    assert rise == sp.eye(2)
    diag = sp.Matrix.hstack(
        *(
            R * (U * cols(q, 0, f, "l") - V * cols(q, 0, f, "r") + k * cols(q, 0, f, "f"))
            for f in [0, 1]
        )
    )
    zeros(dif * diag / (2 * q) - L)
    zeros(dif * R * cols(q, -1, 1, "L"))
    dyn = sp.Matrix.hstack(*(R * cols(q, 0, f, "R") for f in [0, 1]))
    zeros(dyn - q * (q - 1) / (2 * q + 1) * sp.Matrix([[2 * q + 2, 1], [1, 2 * q + 2]]))
    zeros(L.subs(q, q - 1) * dyn - L * q * (q - 1) * (2 * q + 3) / (2 * q + 1))
    pairs = {f"{dt},{ds}": show(pair(dt, ds)) for dt, ds in product([1, 2], repeat=2)}
    for dt in [1, 2]:
        zeros(dif * pair(dt, dt))
    vec = pair(2, 1).subs(p, q - 1)
    zeros(vec - sp.Matrix([-q, q + 3]) / (q + 2))
    assert sp.cancel((L * vec)[0] - (-U + V - 3 * k) / (q + 2)) == 0
    return dict(
        cups=pairs,
        diagonal_response=show(diag.applyfunc(sp.factor)),
        down=show(dyn),
        value=str(sp.factor((L * vec)[0])),
    )


def run():
    return dict(rectangular=test_arrows(), detection=functional())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/neighbours.json", run(), opt.save)
