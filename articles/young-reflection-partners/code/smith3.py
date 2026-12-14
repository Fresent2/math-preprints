"""Smith orders from ranks on successive e-adic truncations.
The boundary is built independently from the full Young word. No input normal
form is used by the elimination. The optional field QQ(v) retains the parameter.
"""

from young import model, contents
from wedge import *
from fractions import Fraction as Fr
from collections import Counter


def youngboundary(n, shape, xi, H):
    D = model(n, shape)
    k = sum(shape)
    I = ident(n**k)
    cs = contents(shape)
    B = {(0, 0): D["E"]}
    for j in reversed(range(k)):
        P = {(1, a): on_site(n, k, j, Y) for a, Y in H.items() if Y}
        W = polyplus(
            P,
            {(0, a): scale(cs[j], Y) for (_, a), Y in P.items()},
            {(0, a): scale(t, I) for a, t in xi.items()},
        )
        B = prod(W, B)
        for i in reversed(range(j)):
            B = prod(
                {
                    (0, 0): plus(scale(cs[i] + cs[j], I), transposition(n, k, i, j)),
                    (1, 0): scale(2, I),
                },
                B,
            )
    U = prod({(0, 0): D["L"]}, B)
    assert prod({(0, 0): D["E"]}, U) == B
    return D, U


def truncate_ranks(matrix, d, at=None):
    """Insert input columns starting with the last e-degree. This is ordinary
    Gaussian elimination on a block Toeplitz operator, reusing earlier pivots."""
    cutoff = max(h for a, h in matrix) * d + 1  # nonzero determinant degree bound
    col = [defaultdict(int) for i in range(d)]
    if at is None:
        X = s.QQ.frac_field("v")
        v = X.gens[0]
        f = lambda z: X.convert(s.Rational(z))
    else:
        v = at
        f = Fr
    for (a, h), M in matrix.items():
        fac = v**a
        for (i, j), val in M.items():
            col[j][h * d + i] += fac * f(val)
    col = [{k: v for k, v in z.items() if v} for z in col]
    piv = {}
    last = 0
    ranks = []
    orders = []
    for step in range(1, cutoff + 1):
        n0 = len(piv)
        for data in col:
            x = {i - step * d: v for i, v in data.items() if i < step * d}
            while x:
                p = min(x)
                z = x.pop(p)
                if p not in piv:
                    piv[p] = {i: v / z for i, v in x.items()}
                    break
                for i, r in piv[p].items():
                    y = x.get(i, 0) - z * r
                    if y:
                        x[i] = y
                    else:
                        x.pop(i, None)
        ranks.append(len(piv))
        rise = len(piv) - n0
        assert rise >= last
        orders.extend([step - 1] * (rise - last))
        if rise == d:
            return orders, ranks
        last = rise
    raise ValueError("determinant vanishes identically in this test")


def specimen(n, kind):
    if kind == "unit square":  # c=e^4, two distinct costs
        D = {0: {(0, 1): 1}, 1: {(2, 3): 1}, 3: {(3, 2): 1}, 4: {(1, 0): 1}}
        if n == 5:
            D[2] = {(4, 4): -1}
        return {3: 1}, D
    if kind == "square zero":
        return {2: 2}, {0: {(0, 1): 1}, 1: {(2, 3): 1}}
    if kind == "balanced nilpotent tail":
        return {1: 1}, {0: {(0, 1): 1}, 1: {(2, 3): 1}}
    if kind == "ramified":
        return {3: 1}, {0: {(0, 1): 1}, 1: {(2, 3): 1}, 2: {(3, 2): 1}, 3: {(1, 0): 1}}
    if kind == "adjoint":
        return {2: 1}, {0: {(0, 1): 1}, 1: {(2, 2): 1}, 2: {(1, 0): 1}}
    if kind == "unit rank two":
        return {1: 1}, {0: {(0, 1): 1, (2, 3): 1}}
    raise KeyError(kind)


def check_smith(n, shape, kind, at=11):
    xi, H = specimen(n, kind)
    # Change of integral basis I+e*E, retaining all off-diagonal corrections.
    E = {(n - 1, 0): 1}
    I = ident(n)
    U = {(0, 0): I, (0, 1): E}
    Winv = {(0, 0): I, (0, 1): scale(-1, E)}
    V = prod(U, {(0, i): M for i, M in H.items()}, Winv)
    H = {j: X for (i, j), X in V.items()}
    H2 = prod(V, V)
    assert all(t == scale(t.get((0, 0), 0), I) for t in H2.values())
    K0 = polyplus({(1, i): X for i, X in H.items()}, {(0, i): scale(a, I) for i, a in xi.items()})
    vec, r0 = truncate_ranks(K0, n, at)
    D, B = youngboundary(n, shape, xi, H)
    exp, ranks = truncate_ranks(B, D["dim"], at)
    vals = sorted(sum(vec[i] for i in t) for t in D["keys"])
    assert exp == vals and min(exp) == min(j for i, j in B)
    assert len(exp) == D["dim"]
    return dict(
        n=n,
        shape=shape,
        kind=kind,
        basis_change="I+e E_(n,1)",
        field="QQ(v)" if at is None else "QQ",
        v=at,
        vector=vec,
        vector_ranks=r0,
        truncated_ranks=ranks,
        smith=exp,
        multiplicities=sorted(Counter(exp).items()),
    )


def smith_checks():
    cases = [
        (3, (2, 1), "adjoint", None),
        (4, (1, 1), "square zero", None),
        (4, (2, 1), "unit square", 11),
        (4, (2, 2), "square zero", 11),
        (4, (3, 1), "ramified", 13),
        (4, (2, 1, 1), "unit rank two", 11),
        (4, (1, 1, 1), "balanced nilpotent tail", 11),
        (5, (2, 1), "unit square", 12),
    ]
    return [check_smith(*c) for c in cases]
