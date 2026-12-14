"""Independent non-harmonic checks in traceless matrix units, n=3.
No harmonic tensors, jet evaluations, or symbolic ladder factors are used.
"""

import argparse
from functools import cache

from certificate import store_or_compare
from fourth import d2_table
from linear import (
    Module,
    Pair,
    Q,
    add,
    dense,
    pairvec,
    rankcert,
    scale,
    unit,
    verify_mod,
)
from resonance import create


@cache
def make(m, nu):
    (g, u, _, _, _), info = create(3, m, nu, Q(1 - m - nu, 2))
    d = info["dimE"] ** 2 - 1
    G = {p: add(x, scale(2, unit(d))) if p[0] == p[1] else x for p, x in g.items()}
    T = Module(f"S({m},{nu})", d, G, u)
    verify_mod(T)
    return T


def run():
    rows = []
    for m, K, U, V, pts in [
        (1, 2, 0, 3, [0, 1]),
        (2, 2, 0, 3, [0, 1, -1, 2]),
        (2, 2, 0, 0, [0, 1]),
        (2, 3, 0, 3, [0, 1]),
        (3, 3, 0, 3, [1, 0]),
    ]:
        T = make(m, V)
        S = make(K, U)
        P = Pair(S, T)
        for z in pts:
            R = S.shift(Q(z, 2))
            W = P.three([pairvec(d2_table(R, T, c)) for c in P.c2])
            cert = rankcert(W)
            c = cert["rank"]
            jump = int(U != V and ((m == K and m >= 2 and abs(z) == 1) or (K == m + 1 and z == 0)))
            assert c == 3 * m - 3 + (K > m) - jump
            rows.append(
                dict(
                    source=[m, V],
                    target=[K, U],
                    centre_difference=z,
                    jump=jump,
                    d2=dense(W),
                    cert=cert,
                )
            )
            print(m, K, U, V, z, W.shape, c, jump, flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/gridcheck.json", run(), opt.save)
