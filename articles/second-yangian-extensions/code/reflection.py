"""Direct filtered lift of the degree-eight V(4,4) generator on the trivial source.
Test the spectral polynomial for paired cochains V(3,3) -> V(4,4) without
using its predicted zero set, then use a direct formula for the two dual actions.
"""

import argparse
from ast import literal_eval
from collections import Counter
from functools import cache

import sympy as sp
from certificate import store_or_compare
from fifth import candidate06, candidate60, kernel_witness, leading4, lower_left, push3
from identities import NAME
from linear import (
    Q,
    accum,
    add,
    bracket,
    comb,
    coord,
    inc,
    mul,
    prodmat,
    scale,
    sub,
)
from resonance import monomials
from syzygy4 import rewrite_j


def marked(k, w, r):
    # On the trivial source all right words drop out.
    out = {}
    for (s, m), a in lower_left(leading4(k), r).items():
        for t, b in rewrite_j(w + s).items():
            n = sum(x.islower() for x in t)
            for (label, right), c in push3(t[n:], m, "").items():
                if not right:
                    inc(out, (t[:n], label), a * b * c)
    return out


def lift():
    h = kernel_witness()
    d = h["other_columns"]
    z = [(*literal_eval(a), Q(v)) for a, v in d.items() if a != "06"]
    assert d["06"] == "1"
    z += candidate06() + candidate60()
    rem = comb([marked(k, w, r) for k, w, r, t in z], [t for k, w, r, t in z])
    corr = marked(0, "e", "")
    assert not rem or {len(w) for w, r in rem} == {2}
    t = Q(coord([corr], [scale(-1, rem)])[0, 0])
    assert not add(rem, scale(t, corr))
    z.append((0, "e", "", t))
    return z, dict(
        symbol=h,
        correction=str(t),
        residue_length_histogram=dict(Counter(len(w) for w, r in rem)),
        residue_after=0,
    )


def evaluate(z, m, delta, dual=False):
    _, E = monomials(3, m)

    def g(i, j, x):
        return bracket(E[i, j], x)

    def J(i, j, x):
        a = m - 1 + delta
        if dual:
            B = sub(
                scale(a, mul(E[i, j], x)), add(*(prodmat(E[i, p], x, E[p, j]) for p in range(3)))
            )
        else:
            B = sub(
                scale(a, mul(E[i, j], x)), add(*(prodmat(E[p, j], x, E[i, p]) for p in range(3)))
            )
        return sub(scale(2, B), add(*(g(i, p, g(p, j, x)) for p in range(3))))

    def letter(c, x):
        if c == "h":
            return sub(J(0, 0, x), J(1, 1, x))
        if c == "k":
            return sub(J(1, 1, x), J(2, 2, x))
        return J(*NAME[c], x)

    top = prodmat(E[0, 2], E[0, 2], E[0, 2])
    target = mul(E[0, 2], top)
    assert target

    @cache
    def calc(w, r):
        if w:
            return letter(w[0], calc(w[1:], r))
        if r:
            return g(*NAME[r[-1].lower()], calc("", r[:-1]))
        return top

    out = {}
    for k, w, r, t in z:
        if k == 0:
            accum(out, t, calc(w, r))
    return Q(coord([target], [out])[0, 0])


def formal(z):
    # Work in QQ[m,d].  A monomial index (i,j) abbreviates x1^i x2^j x3^(m-i-j).
    # We may calculate on formal exponents before every integer specialization.
    from sympy.polys.rings import ring

    R, m, d = ring("m,d", sp.QQ)

    def trans(a, b, u):
        i, j = u
        return (i + (a == 0) - (b == 0), j + (a == 1) - (b == 1)), (R(i), R(j), m - i - j)[b]

    def A(x, c, y):
        if c:
            for pos, t in y.items():
                x[pos] = x.get(pos, R.zero) + c * t
                if not x[pos]:
                    del x[pos]
        return x

    def left(a, b, x):
        out = {}
        for u, c in x.items():
            v, t = trans(a, b, u)
            A(out, c * t, {v: R.one})
        return out

    @cache
    def get(w, r, u):
        def adj(i, j, Y, U):
            v, t = trans(i, j, U)
            return A(left(i, j, Y(U)), -t, Y(v) if t else {})

        if w:

            def y(U):
                return get(w[1:], r, U)

            def current(i, j):
                out = A({}, 2 * (m - 1 + d), left(i, j, y(u)))
                for p in range(3):
                    v, b = trans(i, p, u)
                    if b:
                        A(out, -2 * b, left(p, j, y(v)))

                    def Q1(U, p=p):
                        return adj(p, j, y, U)

                    A(out, -R.one, adj(i, p, Q1, u))
                return out

            if w[0] in "hk":
                i = int(w[0] == "k")
                return A(current(i, i), -R.one, current(i + 1, i + 1))
            return current(*NAME[w[0]])
        if r:
            return adj(*NAME[r[-1].lower()], lambda U: get("", r[:-1], U), u)
        v = {u: R.one}
        for _ in range(3):
            v = left(0, 2, v)
        return v

    total = {}
    for k, w, r, t in z:
        if k == 0:
            A(total, R(sp.Rational(t)), get(w, r, (0, 0)))
    assert set(total) == {(4, 0)}
    coeff = total[4, 0]
    norm = m * (m - 1) * (m - 2) * (m - 3)
    assert coeff == norm * 8 * m * (m + 3) * d * (d - 3) * (d + 3)
    return dict(
        coefficient=str(coeff),
        divisor=str(norm),
        polynomial=str(sp.factor((coeff // norm).as_expr())),
    )


def verify():
    z, v = lift()
    samples = {}
    x = sp.Symbol("d")
    for m in (4, 5, 6):
        pts = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
        f = {}
        for d in pts:
            a = evaluate(z, m, d)
            b = evaluate(z, m, d, True)
            assert (d + 3) * b == (d - 6) * a
            f[d] = a, b
        data = [(d, f[d][0]) for d in (-4, -2, 1, 4)]
        p = sp.Poly(sp.interpolate(data, x), x)
        assert p.degree() == 3
        assert all(p.eval(d) == v[0] for d, v in f.items())
        assert sp.expand(p.as_expr() - p.LC() * x * (x**2 - 9)) == 0
        samples[m] = dict(
            p=str(sp.factor(p.as_expr())),
            values={str(d): list(map(str, val)) for d, val in f.items()},
        )
    v.update(samples=samples, formal=formal(z))
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/reflection.json", verify(), opt.save)
