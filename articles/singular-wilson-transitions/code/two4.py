"""Checks for the second-order boundary graphs.
We keep the coordinate covariance, the signed colour contractions and
the q-normalized algebraic expansion independent until the last tests.
The real-analytic integral reductions are given in the article.
"""

from wedge import *
from itertools import product
from fractions import Fraction as Fr
import sympy as sy


def gaussian():
    P, Q, J, a, c = sy.symbols("P Q J a c", positive=True)
    T = P + Q
    L = T + J
    delta = P - Q
    A = 4 * a**2 * P * Q + J * T
    B = 4 * P * Q + J * T
    X, Y, U, z = sy.symbols("X Y U z", real=True)
    num = sy.Matrix(
        [
            [a * (U - z), -c * (U - z), (-a * X + c * Y) / 2],
            [a * (U + z), c * (U + z), (-a * X - c * Y) / 2],
            [U, 0, -X / 2],
        ]
    )
    det = sy.factor(num.det())
    assert sy.expand(det - c * (a * X * z**2 - c * Y * U * z)) == 0
    M = sy.Matrix([[a * a * T + J, -a * c * delta], [-a * c * delta, c * c * T]])
    assert sy.expand(M.det() - c * c * A) == 0
    C = M.inv() / 2
    cov = C * sy.Matrix([-2 * c, 0])
    assert sy.simplify(cov - sy.Matrix([-c * T, -a * delta]) / A) == sy.zeros(2, 1)
    var = -2 * c * cov[0] + T / (2 * P * Q)

    def zero(x):
        y = sy.cancel(x.subs(c**2, 1 - a**2))
        return y == 0 or sy.cancel(sy.together(x).expand().subs(c**2, 1 - a**2)) == 0

    assert zero(var - T * B / (2 * P * Q * A))
    coeff = sy.factor(a * cov[0] - c * delta / L * cov[1])
    assert sy.cancel(coeff + a * c * B / (A * L)) == 0
    g2 = 2 * P * Q * J * coeff**2 / (A * L**2 * (T * B / (2 * P * Q * A)))
    assert sy.cancel(g2 - 4 * a * a * c * c * P**2 * Q**2 * J * B / (T * A**2 * L**4)) == 0
    t, x, y, R = sy.symbols("t x y R", positive=True)
    q = 4 * x * (1 - x)
    D = 1 + q * y
    subs = {P: t * x, Q: t * (1 - x), J: t * q * y}
    jac = sy.Matrix(list(subs.values())).jacobian([t, x, y]).det()
    assert sy.simplify(jac + q * t**2) == 0
    assert sy.cancel((B / L).subs(subs) - t * q * (1 + y) / D) == 0
    # With the radial t factor stripped off, integrate t exp(-lambda t).
    z2 = ((g2 * jac.subs(t, t) ** 2).subs(subs) / t**2) * (D / q / (1 + y)) ** 4
    assert sy.cancel(z2 - a * a * c * c * y / (4 * (1 + y) ** 3 * (a * a + y) ** 2)) == 0
    syR = R**2 / (1 - R**2)
    assert zero(
        syR * sy.diff(syR, R) ** 2 / (1 + syR) ** 3 / (a * a + syR) ** 2
        - 4 * R**4 / (a * a + c * c * R**2) ** 2
    )
    G = -a / c * (R - a / c * sy.atan(c * R / a))
    assert sy.simplify(sy.diff(G, R) + a * c * R**2 / (a**2 + c**2 * R**2)) == 0
    F = (R**2 + (a / c) ** 2) * sy.atan(c * R / a) - a * R / c
    assert sy.simplify(sy.diff(F, R) - 2 * R * sy.atan(c * R / a)) == 0
    assert sy.simplify(G.subs(R, 1) - F.subs(R, 1) + sy.atan(c / a)) == 0
    angles = []
    for angle in (sy.pi / 6, sy.pi / 4, sy.pi / 3):
        tt = {a: sy.sin(angle), c: sy.cos(angle), R: 1}
        h = 1 - 2 * angle / sy.pi
        pin = sy.simplify(2 * F.subs(tt) / sy.pi)
        vertex = sy.simplify(-G.subs(tt) / sy.pi)
        assert sy.simplify(h - pin - 2 * vertex) == 0 and 0 < float(vertex) < 0.5
        angles.append(dict(theta=str(angle), H=str(h), inside=str(pin), vertex=str(vertex)))
    return dict(
        determinant=str(det),
        gaussian_square=True,
        coefficient_negative=True,
        positive_changes_of_variables=True,
        antiderivatives=True,
        angles=angles,
    )


def colour(n, k, r):
    m = n - 1
    b = comb(m, r)
    w = comb(n, k)
    h = ident(b)
    I = ident(w * b)
    pairs = list(product(range(n), repeat=2))
    A = {(i, j): lie(n, {(i, j): 1}, k) for i, j in pairs}
    eps = {(i, j): (-1 if (i == m) != (j == m) else 1) for i, j in pairs}
    Z = plus(ident(n), {(m, m): -n})
    WZ = kron(lie(n, Z, k), h, b)
    U = {
        (i, j): plus({(i, j): 1}, {(m, m): -1} if i == j else {})
        for i in range(m)
        for j in range(m)
    }
    M = {
        (i, j): plus(scale(n, lie(m, {(j, i): 1}, r)), scale(-r, h) if i == j else {})
        for i, j in U
    }
    L = {ij: lie(n, H, k) for ij, H in U.items()}
    C = plus(*(kron(L[i], M[i], b) for i in U))  # n C_h
    C2 = mul(C, C)
    nr = plus(
        *(scale(n * eps[i, j], mul(A[i, j], A[j, i])) for i, j in pairs), scale(-k * k, ident(w))
    )
    V = kron(nr, h, b)  # n * 4 A0
    assert mul(V, C) == mul(C, V)
    cr = plus(*(kron(mul(L[i], L[j]), mul(M[j], M[i]), b) for i in U for j in U))
    assert cr == plus(C2, scale(n * m, C), scale(-n * r, WZ))
    inside = {}
    for ix, H in U.items():
        H0 = L[ix]
        inner = plus(
            *(scale(eps[i, j], mul(mul(A[i, j], H0), A[j, i])) for i, j in pairs),
            *(scale(-eps[i, j], mul(mul(H0, A[i, j]), A[j, i])) for i, j in pairs),
        )
        # Directly contract the tr([E_ji,E_lk] H) at the cubic vertex.
        terms = []
        for i, j in pairs:
            for u, v in pairs:
                f = int(i == v) * H.get((u, j), 0) - int(u == j) * H.get((i, v), 0)
                if f:
                    terms.append(scale(f * eps[u, v], mul(A[i, j], A[u, v])))
        assert plus(*terms) == inner
        inside[ix] = inner
    D = plus(*(kron(inside[i], M[i], b) for i in U))  # n D
    assert D == plus(scale(2 - n, C), scale(2 * r, WZ))
    assert plus(scale(2, cr), scale(-2, C2), scale(n, D)) == scale(n * n, C)
    assert D  # vertex omission changes the answer
    corrected = plus(scale(4, C2), mul(V, C))  # 2n^2 [2 C_h^2+2 A0 C_h]
    if k == 1:
        F = plus(*(kron({(i, j): 1}, lie(m, {(j, i): 1}, r), b) for i, j in U))
        p = kron(ident(m), h, b)
        tau = plus(I, scale(-2, p))

        def expansion(f, t):
            # q-normalized Cayley block, times the determinant scalar
            X = plus(scale(Fr(n - 2, 4), p), f)
            g = Fr(2 - n, 4) - Fr(1 + 8 * t, 4 * n)
            E2 = plus(scale(-2, mul(X, X)), scale(-2 * g, X), scale(g * g / 2, tau))
            return mul(E2, tau)

        assert corrected == scale(2 * n * n, plus(expansion(F, r), scale(-1, expansion({}, 0))))
    double = None
    if r == 2 and k >= r and 2 * r <= m and k <= n - r:
        src = edges(n, k).index(tuple(range(2, 4)) + tuple(range(4, 4 + k - r)))
        target = edges(n, k).index(tuple(range(2)) + tuple(range(4, 4 + k - r)))
        x = edges(m, r).index((2, 3))
        y = edges(m, r).index((0, 1))
        double = Fr(corrected[target * b + x, src * b + y], 2 * n * n)
        assert double == 8
    return dict(
        N=n,
        k=k,
        r=r,
        dimension=w * b,
        trace_brackets=len(U) * n**4,
        N_times_vertex_nonzero=len(D),
        N_times_vertex_first=[min(D), D[min(D)]],
        corrected_scaled_sparse_entries=len(corrected),
        cayley_coefficient_checked=(k == 1),
        double_transition=None if double is None else int(double),
    )


def go():
    return dict(
        geometry=gaussian(),
        colours=[
            colour(*z)
            for z in [
                (3, 1, 1),
                (3, 1, 2),
                (3, 2, 1),
                (5, 1, 1),
                (5, 1, 2),
                (5, 2, 1),
                (5, 2, 2),
                (5, 3, 2),
                (7, 1, 3),
                (7, 2, 2),
                (7, 3, 2),
            ]
        ],
    )
