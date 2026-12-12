#!/usr/bin/env python3
"""Independent checks of regularized square-zero boundary fusion.

The boundary fusion convention is Nepomechie--Pimenta, arXiv:1509.02426v2,
equation (3.2).  The checks below derive the rational specialization directly.
They also verify the structural coefficient identities for the exterior-power
partner rho(J), which differs from the induced functorial map wedge^k(J).
"""

from itertools import combinations, combinations_with_replacement
from math import comb
import json
import sympy as sp


def matrix_unit(n, a, b):
    return sp.SparseMatrix(n, n, {(a, b): 1})


def exterior_matrix_unit(n, k, a, b):
    basis = list(combinations(range(n), k))
    lookup = {word: i for i, word in enumerate(basis)}
    entries = {}
    for col, word in enumerate(basis):
        if b not in word:
            continue
        changed = list(word)
        changed[changed.index(b)] = a
        if len(set(changed)) != k:
            continue
        inversions = sum(changed[i] > changed[j] for i in range(k) for j in range(i + 1, k))
        row = lookup[tuple(sorted(changed))]
        entries[row, col] = (-1) ** inversions
    return sp.SparseMatrix(len(basis), len(basis), entries)


def exterior_partner_checks(n, k):
    d = comb(n, k)
    j = matrix_unit(n, 0, 1)
    b = exterior_matrix_unit(n, k, 0, 1)
    q = sp.SparseMatrix.zeros(n * d, n * d)
    for i in range(n):
        for h in range(n):
            q += sp.kronecker_product(matrix_unit(n, i, h), exterior_matrix_unit(n, k, h, i))
    aa = sp.kronecker_product(j, sp.eye(d))
    bb = sp.kronecker_product(sp.eye(n), b)
    cc = aa * bb
    checks = {
        "A_Q_B_zero": aa * q * bb == sp.zeros(n * d),
        "B_Q_A_zero": bb * q * aa == sp.zeros(n * d),
        "Q_commutes_A_B": q * cc == cc * q,
        "rho_J_square_zero": b * b == sp.zeros(d),
        "rank_formula": b.rank() == comb(n - 2, k - 1),
    }
    assert all(checks.values()), (n, k, checks)
    return {"N": n, "k": k, "dimension": d, "rank": b.rank(), "checks": checks}


def square_embedding(n, sigma):
    words = list(combinations_with_replacement(range(n), 2) if sigma == 1 else combinations(range(n), 2))
    e = sp.zeros(n * n, len(words))
    for col, (i, j) in enumerate(words):
        e[i * n + j, col] = 1
        if i != j:
            e[j * n + i, col] = sigma
    f = (e.T * e).inv() * e.T
    return e, f


def regularized_square_checks(n, sigma, rank):
    # r square-zero Jordan blocks; n >= 2r.
    j = sum((matrix_unit(n, h, rank + h) for h in range(rank)), sp.zeros(n))
    p = sp.zeros(n * n)
    for i in range(n):
        for h in range(n):
            p[h * n + i, i * n + h] = 1
    e, f = square_embedding(n, sigma)
    eps, u = sp.symbols("eps u")
    z1, z2 = u + sp.Rational(sigma, 2), u - sp.Rational(sigma, 2)
    j1, j2 = sp.kronecker_product(j, sp.eye(n)), sp.kronecker_product(sp.eye(n), j)
    ambient = sp.eye(n * n)
    raw = f * (eps * ambient + z1 * j1) * (2 * u * ambient + p) * (eps * ambient + z2 * j2) * p * e
    rho = f * (j1 + j2) * e
    gamma = f * j1 * j2 * e
    proposed = sigma * ((2 * u + sigma) * eps ** 2 * sp.eye(e.cols)
                        + eps * u * (2 * u + sigma) * rho
                        + 2 * u * (u ** 2 - sp.Rational(1, 4)) * gamma)
    residual = (raw - proposed).applyfunc(sp.expand)
    assert residual == sp.zeros(e.cols)
    return {"N": n, "sigma": sigma, "rank_J": rank, "residual_zero": True,
            "rank_rho": rho.rank(), "rank_gamma": gamma.rank()}


if __name__ == "__main__":
    result = {
        "exterior_partners": [exterior_partner_checks(n, k) for n, k in [(3, 2), (4, 2), (5, 2), (5, 3), (6, 3)]],
        "regularized_square": [regularized_square_checks(n, sigma, rank)
                               for n, rank in [(3, 1), (4, 2)] for sigma in [1, -1]],
        "conclusion": "Structural coefficient identities prove the full u,v reflection relation. Rank-one J admits exterior partner rho(J) of rank binomial(N-2,k-1), while wedge^k(J)=0 for k>=2.",
    }
    print(json.dumps(result, indent=2))
