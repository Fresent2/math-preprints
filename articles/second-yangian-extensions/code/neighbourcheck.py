"""Construct actual middle modules Z and compare two pairs of products via O,Z.
Use polynomial monomials and the unshifted second RTT coefficient."""

import argparse
from functools import cache

from certificate import store_or_compare
from fourth import d2_table
from linear import (
    IJ,
    Module,
    Pair,
    Q,
    add,
    cup,
    dense,
    mul,
    pairvec,
    rankcert,
    scale,
    sub,
    unit,
    verify_mod,
    writearr,
)
from resonance import circle, create, monomials


def tensor(x, y, n):
    return {(a * n + c, b * n + d): w * t for (a, b), w in x.items() for (c, d), t in y.items()}


@cache
def rect(r, t):
    va, E = monomials(3, r + 3)
    vb, F = monomials(3, r)
    a = (t + 1 + r + 2) / 2
    b = t + 1 - a
    u, v = len(va), len(vb)
    L = {p: tensor(E[p], unit(v), v) for p in IJ}
    R = {p: tensor(unit(u), {(j, i): x for (i, j), x in F[p].items()}, v) for p in IJ}
    G = {p: sub(L[p], R[p]) for p in IJ}
    for j in range(3):
        G[j, j] = add(G[j, j], unit(u * v))
    B = {
        (i, j): sub(
            sub(scale(a, L[i, j]), scale(b, R[i, j])),
            add(*(mul(L[h, j], R[i, h]) for h in range(3))),
        )
        for i, j in IJ
    }
    T = Module(f"Z{r}", u * v, G, circle(B, 3))
    verify_mod(T)
    return T


@cache
def leaf(m, nu, t):
    (g, u, A, B, _), info = create(3, m, nu, (Q(3, 2) + t - (m - 1 + nu)) / 2)
    d = info["dimE"] ** 2 - 1
    G = {p: add(x, scale(2, unit(d))) if p[0] == p[1] else x for p, x in g.items()}
    T = Module(f"S{m}", d, G, u)
    verify_mod(T)
    return T, A, B


@cache
def arrow(S, T):
    P = Pair(S, T)
    (X,) = P.b1()
    return X


def check(m, k, z):
    T, _, b = leaf(m, 3, 0)
    S, a, _ = leaf(k, 0, z)
    r = m - 2 if z == 1 else m - 1
    g = Q(1 if z == 1 else -1, 2)
    Z = rect(r, g)
    y = arrow(S, Z)
    x = arrow(Z, T)
    P = Pair(S, T)
    D = P.two([cup(a, b), cup(y, x)])
    L = P.d1
    aug = rankcert(L.row_join(D))
    assert aug["rank"] == L.rank() + 2
    R = P.three([pairvec(d2_table(S, T, h)) for h in P.c2])
    assert (R * D).is_zero_matrix and R.rank() + aug["rank"] == D.rows
    return dict(
        source=m,
        target=k,
        z=z,
        r=r,
        g=str(g),
        middle_dimension=Z.n,
        incoming=writearr(x),
        outgoing=writearr(y),
        d1=dense(L),
        d2=dense(R),
        products=dense(D),
        minor=aug,
    )


def run():
    rows = []
    for i in [(1, 2, 0), (2, 2, 1), (2, 2, -1), (2, 3, 0), (3, 3, 1)]:
        h = check(*i)
        print(i, h["middle_dimension"], h["minor"]["rank"], flush=True)
        rows.append(h)
    assert not Pair(rect(0, Q(1, 2)), leaf(1, 3, 0)[0]).b1()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/neighbourcheck.json", run(), opt.save)
