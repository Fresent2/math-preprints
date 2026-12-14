"""Tests for braided reconstruction, singular rank and special values."""

from exterior import *
import sympy as sp


def reshape(d, M):
    """Matrix of Z -> tr_1((Z tensor 1)M) in row-major order."""
    return {((i % d) * d + j % d, (j // d) * d + i // d): t for (i, j), t in M.items()}


def realign(n):
    d = comb(n, 2)
    P = flip(d)
    R = bulk(n)
    B = [reshape(d, mul(P, M)) for M in R]
    U = ident(d * d)
    # Build the two trace-orthogonal projectors independently of the fused bulk.
    C0 = {(i * d + i, j * d + j): 1 for i in range(d) for j in range(d)}
    adj = {}
    for i in range(n):
        for j in range(n):
            X = lie(n, {(i, j): 1})
            Y = lie(n, {(j, i): 1})
            t = {
                (a * d + b, c * d + e): v * w for (a, b), v in X.items() for (e, c), w in Y.items()
            }
            adj = plus(adj, t)
    I = sym_mat(d * d, U)
    S = sym_mat(d * d, C0) / d
    A = (sym_mat(d * d, adj) - 2 * (n - 1) * S) / (n - 2)
    Z = I - A - S
    assert A**2 == A and S**2 == S and Z**2 == Z
    assert [sym_mat(d * d, M) for M in B] == [
        n * (n - 1) * S,
        (2 * n - 1) * S + (n - 1) * A + Z,
        I,
    ]
    ranks = {}
    for val in (0, -1, -n, 1 - n, 2):
        obs = sym_mat(d * d, pval(B, val)).to_DM().rank()
        pred = sum(
            t
            for x, t in [
                ((val + n) * (val + n - 1), 1),
                (val * (val + n - 1), n * n - 1),
                (val * (val + 1), d * d - n * n),
            ]
            if x
        )
        assert obs == pred
        ranks[str(val)] = obs
    return dict(n=n, realigned_ranks=ranks, projectors=[1, n * n - 1, d * d - n * n])


def jets():
    out = dict(channels=[], collisions=[], same_argument=[])
    for n in (4, 5, 6, 7):
        out["channels"].append(realign(n))
        d = comb(n, 2)
        I = ident(d)
        Q = ident(n - 2)
        D = {(0, n - 1): 1}
        K = [I, lie(n, D)]
        H = {(0, n - 3): 1}
        B = [corner(n, plus(scale(2, Q), H)), corner(n, scale(2, H))]
        for t, F, Y in [(0, K, I), (sp.Rational(-1, 2), B, corner(n, scale(2, Q)))]:
            assert pval(F, t) == Y and not re(d, bulk(n), F) and not re(d, bulk(n), [Y])
            assert any((i, j) not in Y for i, j in F[1])
            # Test the equation with the value fixed and the first v-derivative.
            W = re(d, bulk(n), F, [Y])
            fixed = polyplus(*({(i, 0): scale(t**j, E)} for (i, j), E in W.items()))
            change = polyplus(
                *({(i, 0): scale(j * t ** (j - 1), E)} for (i, j), E in W.items() if j)
            )
            assert not fixed and change
            out["collisions"].append(
                dict(
                    N=n,
                    t=str(t),
                    first_jet_separates=True,
                    first_nonzero=[
                        min(change)[0],
                        list(min(change[min(change)])),
                        str(change[min(change)][min(change[min(change)])]),
                    ],
                )
            )
        # Multiply a flag by a scalar with a zero and a simple pole.
        u = sp.Symbol("u")
        h = {(i, i): 1 if i == 0 else -1 for i in range(n - 2)}
        U = corner(n, plus(scale(2, Q), h))
        V = corner(n, scale(2, h))
        M = sym_mat(d, U) + u * sym_mat(d, V)
        f = (u - 2) / (2 * u + 3)
        scaled = M * f
        pole = sp.Rational(-3, 2)
        lead = scaled.applyfunc(lambda z: sp.cancel((u - pole) * z).subs(u, pole))
        assert (
            scaled.subs(u, 2).rank() == 0 and M.subs(u, 2).rank() == n - 2 and lead.rank() == n - 3
        )
        assert M.rank() == n - 2
        out["same_argument"].append(
            dict(
                N=n,
                common_scalar=str(f),
                zero_point=2,
                raw_zero_rank=0,
                generic=n - 2,
                primitive_rank_at_zero_of_f=n - 2,
                pole=str(pole),
                residue_rank=n - 3,
            )
        )
    return out
