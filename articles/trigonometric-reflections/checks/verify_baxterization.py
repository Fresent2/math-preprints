#!/usr/bin/env python3
"""Independent exact verification of RV crossing Baxterizations.

Requires Python 3 and SymPy. Run:
    python work/literature/verify_baxterization.py

The matrix is constructed directly from RV's braided coefficients, with a
second construction from the constant Hecke matrix. All parameters remain
symbolic. No random numeric substitutions are used in the certification.
"""

import json
import sympy as sp


def is_zero_matrix(matrix):
    return all(sp.cancel(entry) == 0 for entry in matrix)


def hecke(n, q):
    out = sp.zeros(n * n)
    for i in range(n):
        for j in range(n):
            col = i * n + j
            if i == j:
                out[col, col] = q
            else:
                out[j * n + i, col] = 1
                if i > j:
                    out[col, col] = q - 1 / q
    return out


def rv_braided(n, q, z):
    """Literal a(z), b_ij(z) construction, including diagonal coefficient 1."""
    out = sp.zeros(n * n)
    denominator = q - z / q
    for i in range(n):
        for j in range(n):
            col = i * n + j
            if i == j:
                out[col, col] = 1
            else:
                out[j * n + i, col] = (1 - z) / denominator
                out[col, col] = (q - 1 / q) * (z if i < j else 1) / denominator
    return out


def reflection_residual(T, q, u, v, ku, kv):
    n = ku.rows
    identity = sp.eye(n * n)
    h = q - 1 / q
    r_x = (1 - u / v) * T + h * u / v * identity
    r_y = (1 - u * v) * T + h * u * v * identity
    k_u = sp.kronecker_product(sp.eye(n), ku)
    k_v = sp.kronecker_product(sp.eye(n), kv)
    return r_x * k_u * r_y * k_v - k_v * r_y * k_u * r_x


def main():
    n = 4
    q, u, v, c, alpha, z = sp.symbols("q u v c alpha z", nonzero=True)
    identity = sp.eye(n)
    identity2 = sp.eye(n * n)
    T = hecke(n, q)
    h = q - 1 / q
    Q = sp.zeros(n)
    Q[2, 0] = Q[1, 3] = 1
    P = sp.diag(0, 0, 1, 1) + Q
    Q2 = sp.kronecker_product(identity, Q)
    P2 = sp.kronecker_product(identity, P)

    assertions = {
        "hecke_identity": is_zero_matrix(T * T - h * T - identity2),
        "rv_convention_match": is_zero_matrix(
            (q - z / q) * rv_braided(n, q, z) - ((1 - z) * T + h * z * identity2)
        ),
        "Q_square_zero": is_zero_matrix(Q * Q),
        "Q_constant_RE": is_zero_matrix(T * Q2 * T * Q2 - Q2 * T * Q2 * T),
        "P_idempotent": is_zero_matrix(P * P - P),
        "P_constant_RE": is_zero_matrix(T * P2 * T * P2 - P2 * T * P2 * T),
    }
    unipotent = lambda w: identity + c * (w - 1 / w) * Q
    idempotent = lambda w: identity + (w - 1 / w) / (alpha - w) * P
    assertions["unipotent_spectral_RE_256_entries"] = is_zero_matrix(
        reflection_residual(T, q, u, v, unipotent(u), unipotent(v))
    )
    assertions["idempotent_spectral_RE_256_entries"] = is_zero_matrix(
        reflection_residual(T, q, u, v, idempotent(u), idempotent(v))
    )
    assertions["unipotent_unitarity"] = is_zero_matrix(unipotent(u) * unipotent(1 / u) - identity)
    assertions["unipotent_regular"] = unipotent(sp.Integer(1)) == identity
    assertions["unipotent_determinant_one"] = sp.factor(unipotent(u).det()) == 1

    result = {
        "sympy_version": sp.__version__,
        "assertions": assertions,
        "unipotent_determinant": str(sp.factor(unipotent(u).det())),
        "idempotent_determinant": str(sp.factor(idempotent(u).det())),
        "offdiagonal_support": [[3, 1], [2, 4]],
        "crossing_chords": [[1, 3], [2, 4]],
    }
    print(json.dumps(result, indent=2))
    assert all(assertions.values()), "At least one exact verification failed"


if __name__ == "__main__":
    main()
