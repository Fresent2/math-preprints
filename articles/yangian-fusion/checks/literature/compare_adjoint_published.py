#!/usr/bin/env python3
"""Exact block and rank comparison with Dahiya--Mukhin, 2503.09845v1, (6.6).

This is a comparison against an explicitly cited published formula, not an
independent construction of the 64-by-64 Yangian intertwiner.  The project's
separate tensor-basis calculation must establish that construction.

Run: python compare_adjoint_published.py
"""

import json
import sympy as sp

u = sp.symbols("u")
d = (1 - u) ** 2 * (3 - u)
f = sp.Matrix([
    [3 * (1 - u), u * (1 - u ** 2)],
    [u * (10 - u ** 2), 3 * (1 + u)],
])

# After multiplication by the common denominator d, the scalar channel
# coefficients and the adjoint multiplicity block are polynomial.
channels = [
    ("27", 27, d),
    ("10+10bar", 20, (1 - u) * (3 - u) * (1 + u)),
    ("1", 1, (1 - u) * (1 + u) * (3 + u)),
]

# The project's unbraided cubic is given in the f,d multiplicity basis.
# Braiding multiplies its output by D, since f is antisymmetric and d
# symmetric.  Under s=-u a CONSTANT basis change matches the published
# multiplicity block, so this comparison is stronger than matching ranks.
s = sp.symbols("s")
M = sp.Matrix([
    [s ** 3 - sp.Rational(11, 2) * s - 3, -sp.Rational(9, 2) * s],
    [-sp.Rational(5, 2) * s, s ** 3 - sp.Rational(11, 2) * s + 3],
])
D = sp.diag(-1, 1)
S = sp.Matrix([[3, -3], [5, 5]])
block_difference = (D * M.subs(s, -u) * S - S * f).applyfunc(sp.expand)
assert block_difference == sp.zeros(2)
assert S.det() != 0

local_unbraided = {
    "27": (s + 1) ** 2 * (s + 3),
    "10+10bar": (s - 1) * (s + 1) * (s + 3),
    "1": (s - 3) * (s - 1) * (s + 1),
}
flip_sign = {"27": 1, "10+10bar": -1, "1": 1}
scalar_checks = {
    name: sp.expand(flip_sign[name] * local_unbraided[name].subs(s, -u) - coeff) == 0
    for name, _, coeff in channels
}
assert all(scalar_checks.values())

rows = []
for point in [-3, -1, 1, 3]:
    scalar_rank = sum(dim for _, dim, coeff in channels if coeff.subs(u, point) != 0)
    multiplicity_rank = f.subs(u, point).rank()
    rows.append({
        "published_u": point,
        "project_s_equals_minus_u": -point,
        "adjoint_multiplicity_rank": multiplicity_rank,
        "adjoint_isotypic_rank": 8 * multiplicity_rank,
        "total_primitive_rank": scalar_rank + 8 * multiplicity_rank,
    })

out = {
    "source": "https://arxiv.org/pdf/2503.09845v1",
    "source_location": "Corollary 6.5, equation (6.6)",
    "common_denominator": str(sp.expand(d)),
    "multiplicity_block_determinant": str(sp.factor(f.det())),
    "exact_constant_multiplicity_basis_change": {
        "identity": "D M(-u) S = S f(u)",
        "D": [[-1, 0], [0, 1]],
        "S": [[3, -3], [5, 5]],
        "det_S": int(S.det()),
        "all_polynomial_coefficients_zero": block_difference == sp.zeros(2),
    },
    "exact_scalar_channel_matches_after_flip": scalar_checks,
    "rank_table": rows,
    "project_order_rank_table": sorted(rows, key=lambda row: row["project_s_equals_minus_u"]),
    "scope": "Complete scalar and multiplicity block comparison with a constant basis change; no inferred composition series or Loewy lattice.",
}
print(json.dumps(out, indent=2))
