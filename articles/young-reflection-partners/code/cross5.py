"""Unequal diagrams. Use the full tensor product space, including all multiplicities."""

from fusion5 import *
from smith3 import youngboundary
from fibres import hashdata, obj


def two_lines(n, lam, nu, opposite=False):
    D = model(n, lam)
    k = D["k"]
    d = model(n, nu)["dim"]
    a = kron(D["E"], ident(d), d)
    b = kron(D["L"], ident(d), d)
    U, _ = reduced([a])
    R = wordR(n, nu, opposite)
    for j in reversed(range(k)):
        F = subst(R, D["cs"][j])
        U = uniprod([at(M, j, k, n, d) for M in F], U)
    out = [mul(b, M) for M in U]
    assert all(mul(a, X) == Y for X, Y in zip(out, U))
    return primitive_poly(out)[0]


def diagonal(lam):
    D, W = youngboundary(
        4, lam, {1: 2}, {0: {(0, 3): 1}, 1: {(1, 1): 1, (2, 2): -1}, 2: {(3, 0): 1}}
    )
    order = min(j for i, j in W)
    B = [W.get((i, order), {}) for i in range(1 + max(i for i, j in W if j == order))]
    K, g = primitive_poly(B)
    assert not mixed_check(4, lam, 1, K)
    return K, order


def cross(lam, nu):
    n = 4
    d1 = model(n, lam)["dim"]
    d2 = model(n, nu)["dim"]
    A, p = diagonal(lam)
    B, q = diagonal(nu)
    C = vector_boundary(n, lam, 1)[0]
    X = two_lines(n, lam, nu)
    Y = two_lines(n, lam, nu, True)

    def residual(U, V):
        L = {(i, 0): kron(Z, ident(d2), d2) for i, Z in enumerate(U)}
        M = {(0, i): kron(ident(d1), Z, d2) for i, Z in enumerate(V)}
        R = shift(X, -1)
        G = shift(Y, 1)
        return polyplus(prod(R, L, G, M), pscale(-1, prod(M, G, L, R)))

    assert not residual(A, B)
    fail = residual(C, B)
    assert fail
    return dict(
        shapes=[lam, nu],
        N=n,
        dimension=d1 * d2,
        constituent_swaps=sum(lam) * sum(nu),
        boundary_orders=[p, q],
        boundaries=[[obj(x) for x in f] for f in (A, B, C)],
        crossing_degrees=[len(X) - 1, len(Y) - 1],
        crossings_hash=hashdata([[obj(x) for x in f] for f in (X, Y)]),
        aligned_zero=True,
        misaligned_witness=witness(fail),
    )
