"""Independent gluon/ghost, vacuum and overlap checks at order two.
Schwinger weights are not rescaled until the radial integration.
All matrices are in the ordered exterior bases.
"""

from wedge import *
import sympy as sy
from itertools import product


def numerator():
    f = sy.Matrix(sy.symbols("f0:3"))
    g = sy.Matrix(sy.symbols("g0:3"))
    x, y, w, X, Y, W = sy.symbols("x y w X Y W")
    p = sy.Matrix([x, y, 2 * w])
    q = sy.Matrix([X, Y, 2 * W])
    S = sy.diag(-1, 1, -1)

    def vector(a):
        return sy.Matrix(3, 3, lambda i, j: sum(sy.LeviCivita(i, j, k) * a[k] for k in range(3)))

    def mixed(A, B):
        u = p - A * q
        v = p - B * q
        U = vector(u) * A
        V = vector(v) * B
        G = sum(
            vector(f)[j, k] * vector(g)[m, n] * U[j, m] * V[k, n]
            for j, k, m, n in product(range(3), repeat=4)
        )
        H = (A * u).dot(g) * v.dot(f) + (B * v).dot(g) * u.dot(f)
        return sy.factor(H - G)

    assert mixed(S, S) == mixed(sy.eye(3), sy.eye(3)) == 0
    R = mixed(sy.eye(3), S)
    assert sy.expand(R - 4 * (y - Y) * (p.dot(f) * g[1] - f[1] * q.dot(g))) == 0
    z, a, c = sy.symbols("z a c")
    F = sy.Matrix([2 * a * (w - z), -2 * c * (w - z), -a * x + c * y])
    G = sy.Matrix([2 * a * (W - z), -2 * c * (W - z), -a * X + c * Y])
    assert R.subs(dict(zip(g, [2 * W, 0, -X]))).expand() == 0
    assert R.subs(dict(zip(f, [2 * w, 0, -x]))).expand() == 0
    raw = R.subs(dict(zip(list(f) + list(g), list(F) + list(G))))
    assert (raw + 16 * c * z * (y - Y) * (F[2] * (W - z) - G[2] * (w - z))).expand() == 0
    return str(R)


def loop():
    P, Q, D, E, a, c = sy.symbols("P Q D E a c", positive=True)
    J = D + E
    K = D - E
    A = P * Q + J * (P + Q) + 4 * D * E
    B = 4 * E * (P * Q + D * (P + Q))
    L = sy.Matrix([[P + J, -K], [-K, Q + J]])
    assert sy.expand(L.det() - A) == 0
    mu = L.inv() * sy.Matrix([P, Q])
    assert sy.cancel(P + Q - P * mu[0] - Q * mu[1] - B / A) == 0
    # Coordinates eta_1,eta_2,x-X,x+X, with the rank-one y-Y update.
    e = sy.Matrix([1, -1, a, 0]) / c
    M = sy.diag(P, Q, D, E)
    Z = 1 + J * (1 / P + 1 / Q + a**2 / D) / c**2
    assert sy.cancel((M + J * e * e.T).det() - P * Q * D * E * Z) == 0
    V = M.inv() * e / (2 * Z)
    assert all(sy.cancel(z) == 0 for z in ((M + J * e * e.T) * V - e / 2))
    num = -16 * c * (V[0] * (mu[1] - 1) - V[1] * (mu[0] - 1))
    assert sy.cancel(num - 8 * B / (P * Q * Z * A)) == 0
    p, q, d, t, u, v = sy.symbols("p q d t u v", positive=True)
    sub = {P: p * E, Q: q * E, D: d * E}
    # Square of the integrand after integration of the overall scale,
    # in units 1/(32 pi). The common sign follows from B>0.
    l2 = (4**2 / c**4 * B**2 * D * E / ((P * Q) ** 2 * A**4 * Z**3)).subs(sub) * E**4
    l2 *= ((E * A / B).subs(sub)) ** 4
    assert (
        sy.simplify(l2 - d / (c**4 * (p * q) ** 2 * (p * q + d * (p + q)) ** 2 * Z.subs(sub) ** 3))
        == 0
    )
    tr = sy.factor(l2.subs({p: 1 / u, q: 1 / v}) / (u * v) ** 4)
    # t=d (u+v) and 0<u<t/d.
    re = sy.factor((tr.subs(v, t / d - u) * t**2 / d**4).subs(c**2, 1 - a**2))
    assert sy.cancel(re - (1 - a**2) * t**2 / (1 + t) ** 2 / (d + a**2 + (1 + d) * t) ** 3) == 0
    W = -2 / (1 + t) / sy.sqrt(d + a**2 + (1 + d) * t)
    assert sy.simplify(sy.diff(W, d) - (d + a**2 + (1 + d) * t) ** (-sy.Rational(3, 2))) == 0
    xi = sy.symbols("xi", positive=True)
    # t=xi^2-a^2, final integral with xi in (a,infinity).
    H = (2 - 1 / c**2) * sy.atan(xi / c) - xi / (c * (xi**2 + c**2))
    assert sy.cancel(sy.diff(H, xi) - 2 * c * (xi**2 - (1 - c**2)) / (xi**2 + c**2) ** 2) == 0
    U = sy.symbols("U", positive=True)
    Arcsin = (U**2 - 1 / (2 * c**2)) * sy.asin(c * U) + U * sy.sqrt(1 - c**2 * U**2) / (2 * c)
    assert sy.simplify(sy.diff(Arcsin, U) - 2 * U * sy.asin(c * U)) == 0
    angles = []
    for theta in (sy.pi / 6, sy.pi / 4, sy.pi / 3):
        sn = sy.sin(theta)
        cs = sy.cos(theta)
        phi = sy.pi / 2 - theta
        nest = sy.simplify(4 * (phi - Arcsin.subs({U: 1, c: cs})) / sy.pi)
        overlap = sy.simplify(2 * ((2 - 1 / cs**2) * phi + sn / cs) / sy.pi)
        assert sy.simplify(nest + overlap - 4 * phi / sy.pi) == 0
        assert sy.simplify(nest - 2 * (phi / cs**2 - sn / cs) / sy.pi) == 0
        angles.append(dict(theta=str(theta), nested=str(nest), loop_times_32=str(overlap)))
    return dict(
        vertex_tensor=numerator(),
        cutoff_gaussian=True,
        scale_square=True,
        orthant_integral=True,
        angles=angles,
    )


def vacuum(n, k):
    m = n - 1
    w = comb(n, k)
    I = ident(w)
    pairs = list(product(range(n), repeat=2))
    T = {(i, j): lie(n, {(i, j): 1}, k) for i, j in pairs}

    # Use full matrix units and subtract the trace at each contraction.
    def eps(i, j):
        return -1 if (i == m) != (j == m) else 1

    def contract(X):
        return plus(
            *(scale(eps(i, j), mul(mul(T[i, j], X), T[j, i])) for i, j in pairs),
            scale(Fraction(-k * k, n), X),
        )

    S = contract(I)
    A = mul(S, S)
    B = contract(S)
    cross = plus(
        *(scale(eps(i, j), mul(contract(T[i, j]), T[j, i])) for i, j in pairs),
        scale(Fraction(-k * k, n), S),
    )
    assert cross == plus(B, scale(-n, S))
    # Trace in End(V), with the scalar summand killed by each ad.
    ad = {
        u: plus(kron({u: 1}, ident(n), n), scale(-1, kron(ident(n), {u[::-1]: 1}, n)))
        for u in pairs
    }

    def sigma_trace(h):
        return sum(t * eps(i // n, i % n) for (i, j), t in h.items() if i == j)

    M = plus(
        *(
            scale(sigma_trace(mul(ad[i[::-1]], ad[j[::-1]])), mul(T[i], T[j]))
            for i in pairs
            for j in pairs
        )
    )
    assert plus(B, M) == plus(A, scale(2 * n, S))
    # Coefficients of the two angular parameters after summation in 1/32 units.
    assert not plus(scale(-1, A), B, scale(-2 * n, S), M)
    if k == 1:
        tau = {(i, i): (-1 if i < m else 1) for i in range(n)}
        assert S == plus(scale(2 - n, tau), scale(Fraction(-1, n), I))
    return dict(
        N=n,
        k=k,
        n_dim=w,
        loop_diagonal=sorted(set(M.values())),
        signed_casimir=[str(x) for x in sorted(set(S.values()))],
        exact_cancellation=True,
    )


def check():
    return dict(geometry=loop(), vacuum=[vacuum(n, k) for n in (3, 5, 7) for k in range(1, n)])
