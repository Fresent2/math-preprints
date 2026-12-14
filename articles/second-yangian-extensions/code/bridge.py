"""Explicit changes of basis between the archive and the tensor construction.
The archive solver uses unshifted current identities. Check equality of the
FULL cycle spaces, then transport every product, corner and new class.
"""

import argparse
import json
from itertools import product

import sympy as s
from certificate import inv, key, solve, store_or_compare
from coordinates import setup
from fourth import d2_table
from linear import (
    IJ,
    LABELS,
    ROOT,
    Module,
    Pair,
    Q,
    arrcomb,
    comb,
    coord,
    cup,
    dact,
    dense,
    matrix,
    mul,
    null,
    pairvec,
    prodmat,
    readarr,
    readmat,
    unit,
    unpack,
    vec,
    writemat,
)
from products import eta_data


def intertwiners(old, new):
    left = []
    right = []
    for T, S in zip(old, new, strict=True):
        h = Pair(S, T).c0
        eq = matrix([vec({a: dact(S.full[a], T.full[a], m) for a in IJ}) for m in h])
        k = null(eq)
        assert k.cols == 1
        H = comb(h, k[:, 0])
        Hinv = inv(H, T.n)
        assert mul(Hinv, H) == mul(H, Hinv) == unit(T.n)
        for a in IJ:
            assert not dact(S.full[a], T.full[a], H)
            assert not dact(S.g[a], T.g[a], H)
        left.append(H)
        right.append(Hinv)
    return left, right


def sign_run(data, x, A):
    old = [
        Module(label, m.n, readarr(z["G"]), readarr(z["B"]))
        for m, label, z in zip(x, LABELS, data["model_actions"])
    ]
    H, R = intertwiners(old, x)
    ar = {tuple(map(int, k.split(","))): readarr(z) for k, z in data["arrows"].items()}
    assert set(ar) == set(A)

    def phi(i, k, m):
        return prodmat(H[i], m, R[k])

    def table(i, k, Y):
        return {a: phi(i, k, Y[a]) for a in IJ}

    def pairs(i, k, z):
        return pairvec([phi(i, k, m) for m in z])

    factors = {}
    for u, v in ar.items():
        n = vec(table(*u, v))
        m = vec(A[u])
        f = Q(coord([m], [n])[0, 0])
        assert f and (u[0] != u[1] or f == 1)
        factors[u] = f
    answers = {}
    for i, k in product(range(5), repeat=2):
        ij = key(i, k)
        evidence = data["blocks"][ij]
        O = Pair(old[i], old[k])
        N = Pair(x[i], x[k])
        c0 = coord(N.c0, [phi(i, k, m) for m in O.c0])
        c1 = N.one([table(i, k, z) for z in O.c1])
        c2 = N.two([pairs(i, k, z) for z in O.c2])
        c3 = N.three([pairs(i, k, z) for z in O.c3])
        assert all(h.is_square and h.det() for h in (c0, c1, c2, c3))
        assert N.d0 * c0 == c1 * unpack(evidence["d0"])
        assert N.d1 * c1 == c2 * unpack(evidence["d1"])

        def D(P):
            return P.three([pairvec(d2_table(P.S, P.T, z)) for z in P.c2])

        Jold, Jnew = D(O), D(N)
        unreduced = unpack(evidence["d2"])
        assert c3 * Jold == Jnew * c2
        # The kernels in degree two must agree, including on the four
        # D/sign blocks and the D,D block.
        assert Jold.col_join(unreduced).rank() == Jold.rank() == unreduced.rank()
        via = [m for m in range(5) if (i, m) in A and (m, k) in A]
        scale = [factors[i, m] * factors[m, k] for m in via]
        if i != k:
            assert len(set(scale)) == 1
        Bnew = N.two([cup(A[i, m], A[m, k]) for m in via])
        assert c2 * unpack(evidence["products"]) == Bnew * s.diag(*scale)
        res = dict(
            C0=dense(c0),
            C1=dense(c1),
            C2=dense(c2),
            C3=dense(c3),
            J_d2=dense(Jold),
            same_cycle_space=True,
            via=via,
            path_factors=list(map(str, scale)),
        )
        if evidence["new"] is not None:
            data0 = evidence["new"]
            return_scale = scale[via.index(1)]
            y, z = eta_data(x, A, i)
            f = table(i, k, readarr(data0["Y"]))
            delta = N.one([arrcomb([f, y], [1, -return_scale])])
            equiv = N.d0.row_join(N.one([A[i, i]]))
            cob = solve(equiv, delta)
            z1 = N.two([pairs(i, k, list(map(readmat, data0["obstruction"])))])
            z2 = N.two([pairvec(z)])
            correction = solve(N.d1, z1 - return_scale * z2)
            assert N.d1 * correction == z1 - return_scale * z2
            res.update(
                return_factor=str(return_scale),
                corner_difference=dense(delta),
                degree_zero_and_loop=dense(cob),
                eta_coboundary=dense(correction),
            )
        answers[ij] = res
    return dict(
        old_to_tensor=[writemat(z) for z in H],
        inverse=[writemat(z) for z in R],
        scales={key(*u): str(x) for u, x in factors.items()},
        transport=answers,
    )


def main():
    data = json.loads((ROOT / "data/calculation.json").read_text("utf8"))
    return {q: sign_run(data[q], *t) for q, t in zip(["plus", "minus"], setup())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    result = main()
    store_or_compare("data/bridge.json", result, args.save)
    print("Change of basis PASS, both signs.")
