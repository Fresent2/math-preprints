"""Compute the possible last differential with trivial source using the internal Hom."""

from fourth import bigJ
from linear import F, H, add, comb, dact, mul, prodmat, scale, sub, traceless


def Jout(S, T, ij, x):
    i, j = ij
    g = traceless(S.g)
    h = traceless(T.g)
    return add(
        dact(bigJ(S).b[ij], bigJ(T).b[ij], x),
        scale(-3, mul(x, h[ij])),
        *(sub(prodmat(g[i, r], x, h[r, j]), prodmat(g[r, j], x, h[i, r])) for r in range(3)),
    )


def top_form(S, T, z):
    def B(x):
        return Jout(S, T, F, x)

    def E0(x):
        return Jout(S, T, H, x)

    def D(x):
        return dact(S.g[1, 0], T.g[1, 0], x)

    return comb([B(B(z)), E0(B(D(z))), B(E0(D(z))), E0(E0(D(D(z))))], [30, -5, -5, 1])
