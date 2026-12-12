"""Shared exact BCD utilities. All arrays use row-major tensor ordering.

The B-adjoint is G^{-1} X^T G; Q=P^{t_1}. The chosen coevaluation is
Omega=sum (G^{-1})_ij e_i tensor e_j, beta(p tensor q)=B(q,p).
Changing both Omega and beta by epsilon leaves Q unchanged.
"""
import sympy as s


def form(n, eps):
    assert eps in (1, -1)
    assert eps == 1 or n % 2 == 0
    if n % 2:
        m = n // 2
        G = s.zeros(n)
        for i in range(m):
            G[i, m + 1 + i] = G[m + 1 + i, i] = 1
        G[m, m] = 1
        return G
    m = n // 2
    return s.BlockMatrix([[s.zeros(m), s.eye(m)],
                          [eps * s.eye(m), s.zeros(m)]]).as_explicit()


def tensors(G):
    n = G.rows
    P = s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            P[j*n+i, i*n+j] = 1
    inv = G.inv()
    omega = s.Matrix([inv[i,j] for i in range(n) for j in range(n)])
    beta = s.Matrix([[G[j,i] for i in range(n) for j in range(n)]])
    return P, omega * beta, omega, beta


def adjoint(X, G):
    return G.inv() * X.T * G


def polynomial_R(n, eps, z, kappa=None, qsign=1):
    G = form(n, eps)
    P, Q, _, _ = tensors(G)
    if kappa is None:
        kappa = s.Rational(n, 2) - eps
    return z*(z-kappa)*s.eye(n*n) - (z-kappa)*P + qsign*z*Q


def reflection_residual(X, Y, u, v, eps, kappa=None, qsign=1,
                        right_scalar=1):
    n = X.rows
    Ra = polynomial_R(n, eps, u-v, kappa, qsign)
    Rb = polynomial_R(n, eps, u+v, kappa, qsign)
    X1 = s.kronecker_product(X, s.eye(n))
    Y2 = s.kronecker_product(s.eye(n), Y)
    return (Ra*X1*Rb*Y2 - right_scalar*Y2*Rb*X1*Ra).applyfunc(s.expand)


def is_zero(M):
    return all(s.cancel(x) == 0 for x in M)


def first_witness(M):
    for i in range(M.rows):
        for j in range(M.cols):
            if s.expand(M[i,j]) != 0:
                return (i, j, s.factor(M[i,j]))
    return None


def supported(n, eps, C):
    """Return iota C ell with U spanned by the first r basis vectors."""
    r = C.rows
    U = s.eye(n)[:, :r]
    return U * C * U.T * form(n, eps)
