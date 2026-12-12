#!/usr/bin/env python3
"""Adversarial convention check using RV (1.2), (2.1), (2.2) directly.

The bulk matrix is built from the original unbraided constant R_q and
R_{q^{-1}}, rather than from a braided Hecke ansatz. Parameters remain exact.
"""

import json
import sympy as s


def zeros(matrix):
    return all(s.cancel(entry) == 0 for entry in matrix)


def original_rq(n, q):
    """RV R_q = sum q^delta Eii tensor Ejj + h sum_(i<j) Eij tensor Eji."""
    out = s.zeros(n * n)
    for i in range(n):
        for j in range(n):
            out[i * n + j, i * n + j] = q if i == j else 1
            if i < j:
                out[i * n + j, j * n + i] = q - 1 / q
    return out


def main():
    n = 4
    q, u, v, c, alpha = s.symbols("q u v c alpha", nonzero=True)
    flip = s.zeros(n * n)
    for i in range(n):
        for j in range(n):
            flip[j * n + i, i * n + j] = 1
    rq = original_rq(n, q)
    rq_inverse_parameter = original_rq(n, 1 / q)

    # f_(q^-1)(z^-1) = -z f_q(z), so these are precisely the scalar-cleared
    # original RV R matrices, with no independent braided convention choice.
    raw = lambda z: rq - z * flip * rq_inverse_parameter * flip
    raw21 = lambda z: flip * raw(z) * flip
    eye = s.eye(n)
    Q = s.zeros(n)
    Q[2, 0] = Q[1, 3] = 1
    Pstar = s.diag(0, 0, 1, 1) + Q
    families = {
        "U_c": lambda z: eye + c * (z - 1 / z) * Q,
        "V_alpha": lambda z: eye + (z - 1 / z) / (alpha - z) * Pstar,
    }
    result = {"sympy_version": s.__version__, "equation": "RV unbraided (1.2)", "families": {}}
    for name, K in families.items():
        K1u = s.kronecker_product(K(u), eye)
        K2v = s.kronecker_product(eye, K(v))
        residual = raw21(u / v) * K1u * raw(u * v) * K2v - K2v * raw21(u * v) * K1u * raw(u / v)
        good = zeros(residual)
        result["families"][name] = {
            "all_256_components_zero": good,
            "determinant": str(s.factor(K(u).det())),
            "crossing_product_k31_k24": str(s.factor(K(u)[2, 0] * K(u)[1, 3])),
        }
        assert good
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
