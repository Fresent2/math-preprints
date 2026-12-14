"""Two detecting functionals and the exact relation between the three paths."""

import argparse

import sympy as sp
from certificate import store_or_compare
from neighbours import U, V, cols

q, m = sp.symbols("q m")


def summands(m, k, q):
    K = m + int(k == 0)
    r = m - (2 if k == 1 else 1)
    S = sp.Rational(-3) * (K - m)

    def W(j):
        return -4 * (j - 1) * (j + 2) * (K - j + 1) * (K + j + 2) / ((2 * j + 1) * (2 * j + 2))

    def t(j):
        return (
            15
            * j
            * (j + 1)
            / (2 * (j + 2) * (2 * j + 3))
            * ((K - j) / (K - 1) if K == r + 2 else (K + j + 3) / (K + 4))
        )

    def f(j, N, eps):
        return -eps * (j - 1) * ((2 * N + 3) + (2 * j + 1) * (2 * (N - r) - 3)) / 2

    H = (q + 1) * 3 / 2 / (2 * q + 1)
    B = q**2 * (q + 3) * (2 * q + 1) / 9 / (q + 1) / (2 * q + 3)
    a = t(q) * (q + 2) / q**3 / (q + 1)
    g = t(q - 1) / W(q) / (q - 1) / q**3 / (q + 1) * f(q, m, 1) * f(q, K, -1)
    c = t(q) / W(q + 1) / q**3 / (q + 1) ** 2 * f(q + 1, K, -1)
    A = H * a * q * (q + 3) * (2 * q + 1) / 2 / (q + 1) ** 2 / (q + 2)
    G = -H * g * q / (q + 1)
    C = H * S * B * 3 * c / (q + 2)
    return [sp.factor(g) for g in [A, G, C, A + G + C, c]]


def equal(a, b):
    assert sp.cancel(a - b) == 0, (a, b)


def coefficient(q):
    return q**2 * (q + 3) * (2 * q + 1) / 9 / (q + 1) / (2 * q + 3)


def Hratio(q):
    return (q - 1) ** 2 * (q + 1) * (2 * q - 1) / (q * (2 * q + 1))


def norms(j, K, r, shift):
    return (
        15
        * j
        * (j + 1)
        / (2 * (j + 2) * (2 * j + 3))
        * ((K - j) / (K - 1) if shift else (K + j + 3) / (K + 4))
    )


def verify():
    label = sp.Symbol("z")
    D = sp.diag(sp.Rational(1, 2), 1)
    av = sp.Matrix([[sp.Rational(1, 2), sp.Rational(1, 2)]])
    for f in [0, 1]:
        diag = U * cols(q, 0, f, "l") - V * cols(q, 0, f, "r") + label * cols(q, 0, f, "f")
        equal((av * D * diag)[0], -2 * q * (U + V) / (2 * q + 1) / (2 * q + 3))
    equal((av * D * cols(q, -1, 1, "L"))[0], 1)
    equal((av * D * cols(q, -1, 1, "R"))[0], Hratio(q))
    equal(
        coefficient(q) - coefficient(q - 1) * q * (q - 1) * (2 * q + 3) / (2 * q + 1) / Hratio(q),
        2 * q / (2 * q + 1) / (2 * q + 3),
    )
    equal(coefficient(q).subs(q, 1), sp.Rational(2, 15))
    I = {}
    J = {}
    out = {}
    for k in [0, 1, -1]:
        K = m + int(k == 0)
        r = m - (2 if k == 1 else 1)
        norm = norms(q, K, r, k != -1)
        equal(norm.subs(q, 1), 1)
        wS = -4 * q * (q + 3) * (K - q) * (K + q + 3) / (2 * q + 3) / (2 * q + 4)
        wZ = -4 * (q + 2) ** 2 * (r - q + 1) * (r + q + 5) / (2 * q + 4) / (2 * q + 5)
        equal(norm.subs(q, q + 1) / norm, wZ / wS)
        a, b, c, f, v = summands(m, k, q)
        G = (
            -45 * (m + 2 * q**3 + 3 * q**2 + 1) / (8 * m * q * (q + 1) * (2 * q + 1))
            if k == 0
            else (
                -45 * (m + 4 * q**3 + 4 * q**2 + 1) / (8 * q * (m - 1) * (q + 1) * (2 * q + 1))
                if k == 1
                else 45 * (-m + 4 * q**3 + 4 * q**2 - 2) / (8 * q * (m + 4) * (q + 1) * (2 * q + 1))
            )
        )
        equal(f, G.subs(q, q + 1) - G)
        equal(b.subs(q, 1), 0)
        if k == 1:
            equal(a.subs(q, m), 0)
        J[k] = sp.factor(G.subs(q, m + 1) - G.subs(q, 1))
        val = v.subs(q, K - 1) * (-3 * (K + m + 3) + 3 * k) / (K + 1)
        I[k] = sp.factor(val * (m**2 if k == 0 else m**2 * (m - 1) ** 2))
        out[k] = dict(
            ratio=str(norm),
            summands=list(map(str, [a, b, c])),
            primitive=str(G),
            first=str(I[k]),
            second=str(J[k]),
        )
    a, b, c, _, _ = summands(m, 0, q)
    diagonal = a - b + 2 * (m + 2) * c
    primitive = 45 / (8 * m) * (2 * (m + 2) / (q + 1) - 2 * (2 * m + 3) / (2 * q + 1))
    equal(diagonal, primitive.subs(q, q + 1) - primitive)
    equal(primitive.subs(q, m + 1) - primitive.subs(q, 1), sp.Rational(15, 8))
    out[2] = dict(diagonal_sum="15/8", primitive=str(primitive), summand=str(sp.factor(diagonal)))
    d = m * (m + 3)
    top = (m + 1) * (m + 4)
    low = (m - 1) * (m + 2)
    equal(8 * top / (15 * d) * J[-1] + 8 * low / (15 * d) * J[1], 1)
    equal(8 * top / (15 * d) * I[-1] - 8 * low / (15 * d) * I[1], 0)
    equal((8 * top / (15 * d) * J[-1]).subs(m, 1), 1)
    equal(I[0], 45 / (2 * m * (m + 1) * (m + 3)))
    equal(I[1], 45 * m / (2 * (m - 1) * (m + 2)))
    equal(I[-1], 45 * m / (2 * (m + 1) * (m + 4)))
    equal(2 * J[0], sp.Rational(15, 8))
    equal((m - 1) * (m + 2) * I[1] - (m + 1) * (m + 4) * I[-1], 0)
    equal((m - 1) * (m + 2) * J[1] + (m + 1) * (m + 4) * J[-1], 15 * m * (m + 3) / 8)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/diamonds.json", verify(), opt.save)
