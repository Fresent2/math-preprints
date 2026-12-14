"""Bounded-memory verification. Interpolate in u only, keep v polynomial."""

from fusion5 import *
from wedge import norm


def trans_uni(P, t, sgn):
    return [
        plus(*(scale(comb(k, i) * t ** (k - i) * sgn**i, M) for k, M in enumerate(P) if k >= i))
        for i in range(len(P))
    ]


def residual_slice(R, A, B, d, u):
    X = trans_uni(R, u, -1)
    Y = trans_uni(R, u, 1)
    P = kron(pval(A, u), ident(d), d)
    Q = [kron(ident(d), M, d) for M in B]
    # Associate from the right on the LHS and from the left on the RHS.
    L = [mul(P, M) for M in uniprod(Y, Q)]
    H = [mul(M, P) for M in uniprod(Q, Y)]
    deg = len(L) + len(X) - 2
    out = {}
    for k in range(deg + 1):
        z = {}
        for i in range(max(0, k - len(L) + 1), min(len(X), k + 1)):
            z = plus(z, mul(X[i], L[k - i]), scale(-1, mul(H[k - i], X[i])))
        if z:
            out[k] = z
    return out


def full_id(R, K, d):
    # u-degree at most 2*degree(R)+degree(K).
    points = 2 * (len(R) - 1) + len(K)
    for u in range(1, points + 1):
        assert not residual_slice(R, K, K, d, u)
    return points


def deformation(R, P, d, u):
    X = residual_slice(R, [{}, P], [ident(d)], d, u)
    Y = residual_slice(R, [ident(d)], [{}, P], d, u)
    out = {j: z for j in sorted(set(X) | set(Y)) if (z := plus(X.get(j, {}), Y.get(j, {})))}
    if not out:
        return None
    a = min(out)
    i = min(out[a])
    return dict(u=u, v_degree=a, entry=i, value=out[a][i])
