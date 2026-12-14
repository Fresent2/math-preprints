"""Exact braid tangent spaces and second order obstruction tests."""
from __future__ import annotations
import sympy as s
from sympy.polys.matrices import DomainMatrix
from .yb import (I, E, X, Z, tensor, units, local, clean, exact_zero, dim, comm, columns,
                 flip, example, bell, infinitesimal)


def rank_pivots(A):
    D = DomainMatrix.from_Matrix(A, extension=True)
    return D.rref()[1]


def jacobian(R):
    """Complex algebraic derivative. For unitary base points its complex
    kernel is the complexification of the unitary tangent space.
    """
    A, B = [s.SparseMatrix(local(R, 3, i)) for i in (1, 2)]
    AB, BA = A*B, B*A

    def deriv(H):
        U, V = [s.SparseMatrix(local(H, 3, i)) for i in (1, 2)]
        return U*BA+A*V*A+AB*U-V*AB-B*U*B-BA*V
    return columns(deriv(H) for H in units(R.rows))


def quad(R, H):
    A, B = local(R, 3, 1), local(R, 3, 2)
    U, V = local(H, 3, 1), local(H, 3, 2)
    return clean(U*V*A+U*B*U+A*V*U-V*U*B-V*A*V-B*U*V)


def flattened(H):
    return H.reshape(H.rows*H.cols, 1)


def tangent_orbit(R):
    d = dim(R)
    return columns([I*R]+[comm(tensor(x, s.eye(d))+tensor(s.eye(d), x), R)
                          for x in units(d)])


def skew_basis(n):
    for i in range(n):
        yield I*E(n, i, i)
        for j in range(i):
            yield E(n, i, j)-E(n, j, i)
            yield I*(E(n, i, j)+E(n, j, i))


def constrain_real(A):
    B = A.applyfunc(s.expand_complex)
    return B.applyfunc(s.re).col_join(B.applyfunc(s.im))


def unitary_tangent(R, J=None):
    """Independent real-linear check using H=R X, X skew-Hermitian."""
    J = jacobian(R) if J is None else J
    basis = columns(R*X0 for X0 in skew_basis(R.rows))
    return constrain_real(J*basis), basis


def tangent_data(R, recheck=False, extra=()):
    J = jacobian(R)
    piv = rank_pivots(J)
    O = tangent_orbit(R)
    orbit_piv = rank_pivots(O)
    assert exact_zero(J*O)
    assert len(orbit_piv) == 1+dim(R)**2-len(infinitesimal(R))
    ker = J.cols-len(piv)
    D = dict(jacobian_shape=J.shape, pivots=piv, tangent=ker,
             orbit_pivots=orbit_piv, orbit=len(orbit_piv), quotient=ker-len(orbit_piv))
    if recheck:
        A, _ = unitary_tangent(R, J)
        D['skew_real_rank'] = len(rank_pivots(A))
        assert D['skew_real_rank'] == len(piv)
    if extra:
        for H in extra:
            assert exact_zero(J*flattened(H))
            assert exact_zero(R.H*H+H.H*R)
        D['augmented_orbit'] = len(rank_pivots(O.row_join(columns(extra))))
    return D


def obstruction(R, H):
    """For a unitary tangent H, solvability of J K = -quad suffices:
    average a lift with its inverse-adjoint formal power series through t².
    """
    J = jacobian(R)
    if not exact_zero(J*flattened(H)) or not exact_zero(R.H*H+H.H*R):
        raise ValueError("direction is not a unitary braid tangent")
    q = quad(R, H)
    r0, r1 = len(rank_pivots(J)), len(rank_pivots(J.row_join(-flattened(q))))
    entry = next(((i, j, str(q[i, j])) for i in range(q.rows)
                  for j in range(q.cols) if q[i, j] != 0), None)
    return dict(rank=r0, augmented=r1, lifts=(r0 == r1), first_nonzero=entry)


def sector_tangents(R, a=2):
    """Independent phase changes on WW, WU, UW, UU (one is redundant)."""
    d = dim(R)
    p = s.diag(*([1]*a+[0]*(d-a)))
    q = s.eye(d)-p
    return [I*R*tensor(l, r) for l in [p, q] for r in [p, q]]


def examples():
    B, R, R0 = bell(real=True), example(real=True), example(1, 1, real=True)
    F = flip(2)
    return {'bell': tangent_data(B, True),
            'qutrit': tangent_data(R, True, sector_tangents(R)),
            'ordinary_sum': tangent_data(R0, True, sector_tangents(R0)),
            'flip': tangent_data(F, True),
            'flip_obstructed': obstruction(F, I*F*tensor(X, Z)),
            'flip_integrable': obstruction(F, I*F*tensor(Z, Z))}


if __name__ == '__main__':
    print(examples())

