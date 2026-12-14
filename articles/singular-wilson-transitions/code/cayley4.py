"""General irreducible fixed-line labels. Direct determinants over Q(x).
The weights include an arbitrary integral determinant twist."""

from wedge import *
from young import model, addable, Cmat
from functools import reduce


def test_label(m, shape, twist, shared, fuse, top=False):
    D = model(m, shape)
    n = m + 1
    d = D["dim"]
    roots = [n - 2 + 4 * (twist + c) for c in addable(m, shape)]
    l = len(roots)
    I = ident(m * d)
    Full = ident(n * d)
    X = plus(scale(n - 2 + 4 * twist, I), scale(4, Cmat(D)))
    x = s.Symbol("x")
    cp = s.Poly(s.prod(2 * x - a for a in roots), x)
    P = [int(cp.nth(j)) for j in range(l + 1)]
    H = [{} for i in range(l + 1)]
    for i in range(l, 0, -1):
        y = plus(scale(P[i], I), mul(X, H[i]))
        H[i - 1] = {j: Fraction(z, 2) for j, z in y.items()}
    assert scale(-1, mul(X, H[0])) == scale(P[0], I)
    K = [scale(P[0], Full)] + [
        plus(scale(P[i], Full), scale(-4, H[i - 1])) for i in range(1, l + 1)
    ]
    from math import lcm

    multiplier = lcm(*(a.denominator for M in K for a in M.values()))
    cp = s.Poly(multiplier * cp.as_expr(), x)
    K = [{j: int(z * multiplier) for j, z in M.items()} for M in K]
    assert not shared(n, d, K)
    for i in range(m):
        for j in range(m):
            G = plus(
                kron(plus({(i, j): 1}, {(m, m): -1} if i == j else {}), ident(d), d),
                kron(ident(n), D["A"][i, j], d),
            )
            assert all(mul(G, M) == mul(M, G) for M in K)
    # Preserve the first term but distort the scalar q channel at the next order.
    fail = None
    if l >= 2:
        distorted = K.copy()
        distorted[0] = plus(K[0], kron({(m, m): 1}, ident(d), d))
        fail = witness(shared(n, d, distorted))
        assert fail
    chi = sum(shape) + m * twist
    result = dict(
        m=m,
        shape=shape,
        degree=l,
        charge=chi,
        dim=d,
        det_twist=twist,
        pole_candidates4u=roots,
        RE=True,
        Ward=True,
        negative=fail,
    )
    if top:
        T = fuse(n, d, n, K, None if n <= 3 else 0)
        if n <= 3:
            assert all(M == scale(M.get((0, 0), 0), ident(d)) for M in T)
        else:
            assert all(M == scale(M.get((0, 0), 0), {(0, 0): 1}) for M in T)
        W = sum(M.get((0, 0), 0) * (x + n - 1) ** i for i, M in enumerate(T))
        den = (
            factorial(n)
            * s.prod(cp.as_expr().subs(x, x + 2 * i) for i in range(n))
            * s.prod(x + i + j for i, j in combinations(range(n), 2))
        )
        raw = s.factor(W / den)
        # Remove the volume crossing signs. D/Dvac is independent of f(u).
        B = n - 2
        vacuum = (
            (-1) ** m
            * s.prod((2 * x + 4 * j + 4 + B) / (2 * x + 4 * j - B) for j in range(m))
            * s.prod(1 - 1 / (x + i + j) for i, j in combinations(range(n), 2))
        )
        ratio = s.factor(raw / vacuum)
        weight = [twist + (shape[i] if i < len(shape) else 0) for i in range(m)]
        predicted = s.prod(
            (2 * x + B + 4 * (m - i + j))
            * (2 * x - B + 4 * i)
            / ((2 * x + B + 4 * (m - i)) * (2 * x - B + 4 * (i - j)))
            for i, j in enumerate(weight)
        )
        assert s.cancel(predicted - ratio) == 0
        xdual = -x - 2 * n + 2
        assert s.cancel(ratio * ratio.subs(x, xdual)) == 1
        phi = s.Poly(s.fraction(ratio)[0], x)
        psi = s.Poly(s.fraction(ratio)[1], x)
        assert phi.LC() == psi.LC() and phi.degree() == psi.degree()
        h = phi.degree() - 1
        first = (phi.nth(h) - psi.nth(h)) / phi.LC() if h >= 0 else 0
        assert first == 4 * chi, (first, chi, raw, ratio)
        result.update(
            determinant_ratio=str(ratio),
            first_inverse_x=str(first),
            determinant_inputs=d if n <= 3 else 1,
        )
    return result


def run_cayley(shared, fuse):
    return [
        test_label(*z, shared, fuse, top)
        for z, top in [
            ((2, (2,), 0), True),
            ((2, (3, 1), -2), True),
            ((2, (1, 1), 1), True),
            ((4, (2,), 0), False),
            ((4, (2, 1), 0), True),
            ((4, (2, 2), -1), False),
        ]
    ]
