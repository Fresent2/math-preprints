"""Separate orthogonal vector tests in a Witt basis. The bulk is scaled by 2."""

from exterior import *


def rules(d):
    C = {(i * d + d - 1 - i, j * d + d - 1 - j): 1 for i in range(d) for j in range(d)}
    P = flip(d)
    Z = ident(d * d)
    assert mul(C, C) == scale(d, C)
    return [scale(d - 2, P), plus(scale(d - 2, Z), scale(2, P), scale(-2, C)), scale(2, Z)]


def cases(d):
    I = ident(d)
    a = d - 1
    b = d - 2
    J = {(0, b): 1, (1, a): -1}
    T = {(1, a): 1, (b, a): 1, (0, b): -1, (0, 1): -1}
    T2 = mul(T, T)
    assert T2 == {(0, a): -2} and not mul(T2, T)
    # Four times s_0 is d-4.
    for p in range(1, d // 2 + 1):
        L = plus(
            scale(-1, I),
            *[{(i, i): 1, (a - i, a - i): 1, (i, a - i): 1, (a - i, i): 1} for i in range(p)],
        )
        assert mul(L, L) == I
        yield f"symmetric_{p}", [scale(2 * p - d, I), scale(4, L)], True
        if p == 1:
            yield "symmetric_bad_trace", [scale(2 * p - d + 1, I), scale(4, L)], False
        S = {(i, d - 1 - i): 1 for i in range(p)}
        yield f"constant_isotropic_{p}", [S], True
    if d % 2 == 0:
        yield (
            "skew_involution",
            [scale(3, I), {(i, i): 1 if i < d // 2 else -1 for i in range(d)}],
            True,
        )
    yield "skew_square_zero", [scale(2, I), J], True
    yield (
        "skew_length_three",
        [scale(8, I), plus(scale(8, T), scale(d - 4, T2)), scale(4, T2)],
        True,
    )
    yield (
        "skew_length_three_bad",
        [scale(8, I), plus(scale(8, T), scale(d - 3, T2)), scale(4, T2)],
        False,
    )
    L = {(0, 0): 1, (a, a): -1}
    L2 = mul(L, L)
    yield (
        "two_special_lines",
        [
            scale(400 - (d - 4) ** 2, I),
            plus(scale(-8 * (d - 4), I), scale(160, L), scale(8 * (d - 4), L2)),
            plus(scale(-16, I), scale(32, L2)),
        ],
        True,
    )
    for i, H in enumerate([{(0, a): 1}, {(0, a): 1, (1, b): 1}]):
        yield f"isotropic_pencil_{i + 1}", [plus(scale(4, J), scale(d - 4, H)), scale(4, H)], True
        if i == 0:
            yield "isotropic_pencil_bad", [plus(scale(4, J), scale(d - 3, H)), scale(4, H)], False


def orthogonal():
    records = []
    for d in (5, 6, 7, 8, 10):
        R = rules(d)
        for name, K, valid in cases(d):
            z = re(d, R, K)
            assert valid == bool(not z), (d, name, witness(z))
            # For d=6 identify the Witt form explicitly with the wedge form.
            if d == 6:
                # g=diag(1,1,1,1,-1,1) takes anti-diagonal coordinates to wedge coordinates.
                G = ident(6)
                G[4, 4] = -1
                L = [mul(G, mul(M, G)) for M in K]
                assert bool(re(d, bulk(4), L)) == bool(z)
            records.append(
                dict(
                    d=d,
                    case=name,
                    entries=[[[i, j, t] for (i, j), t in m.items()] for m in K],
                    at_two=sym_mat(d, pval(K, 2)).rank(),
                    success=not z,
                    coefficient=witness(z),
                )
            )
    return records


def diagonal_pair():
    """Check the general three-channel block without restricting d."""
    import sympy as sp

    u, v, k, a, b = sp.symbols("u v k a b")
    x = u - v
    y = u + v
    P = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    C = sp.ones(3, 1) * sp.Matrix([[1, 1, 2 * k]])
    R = lambda t: t * (t + k) * sp.eye(3) + (t + k) * P - t * C
    M = lambda t: sp.diag((a + t) * (b - t), (a - t) * (b + t), (a - t) * (b - t))
    E = R(x) * M(u) * R(y) * P * M(v) * P - P * M(v) * P * R(y) * M(u) * R(x)
    F = sp.Matrix(
        [
            [0, k * (a - b), 2 * k * (v - a) * (u - b)],
            [-k * (a - b), 0, 2 * k * (u - a) * (v - b)],
            [-(v - a) * (u - b), -(u - a) * (v - b), 0],
        ]
    )
    assert all(sp.expand(t) == 0 for t in E - 4 * u * v * x * y * (a + b + k - 1) * F)
    return "a+b=1-kappa"
