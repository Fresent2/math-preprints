"""Full polynomial reflection checks: generic rank gap is not pointwise.

These two families are scalar multiples of the SO(6) D2 branch of
Arnaudon et al., math/0304150v3, Proposition 3.1.  No formula is assumed
correct: every entry of the two-variable residual is checked exactly.
"""
from pathlib import Path
import json
import sympy as sp
from compute_diagonal_coefficients import bulk_coefficients

u, v = sp.symbols("u v")
edges, coefficients, _ = bulk_coefficients(4)
d = len(edges)
bulk = [sp.SparseMatrix(d*d, d*d, q) for q in coefficients]

def R(s):
    return bulk[0] + s*bulk[1] + s*s*bulk[2]

families = [
    ("isolated_rank4", [1-2*u] + [1+2*u]*4 + [1-2*u], sp.Rational(1, 2), 4),
    ("isolated_rank5", [(1+u)*(2+u)] + [(1-u)*(2+u)]*4 + [(1-u)*(2-u)], -1, 5),
]
records = []
for name, diagonal, point, rank in families:
    K = sp.diag(*diagonal)
    A = sp.SparseMatrix(sp.kronecker_product(K, sp.eye(d)))
    B = sp.SparseMatrix(sp.kronecker_product(sp.eye(d), K.subs(u, v)))
    residual = R(u-v)*A*R(u+v)*B - B*R(u+v)*A*R(u-v)
    assert all(sp.expand(z) == 0 for z in residual.todok().values())
    determinant = sp.factor(K.det())
    assert determinant != 0
    assert K.subs(u, point).rank() == rank
    records.append({"name": name, "diagonal": [str(z) for z in diagonal],
                    "determinant": str(determinant), "generic_rank": d,
                    "spectral_point": str(point), "isolated_rank": rank,
                    "full_meromorphic_reflection_identity": True})
result = {"N": 4, "basis": [[i+1, j+1] for i,j in edges], "examples": records, "all_checks_passed": True}
Path(__file__).with_name("verify_isolated_rank_examples_results.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
