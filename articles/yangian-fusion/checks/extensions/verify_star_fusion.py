"""Exact two-dimensional block check of fundamental-to-exterior star fusion."""
from pathlib import Path
import json
import sympy as sp

u, xi = sp.symbols("u xi")
flip = sp.Matrix([[0, 1], [1, 0]])
anti = (sp.eye(2) - flip) / 2
vector = sp.Matrix([1, -1])
results = {}
for name, h_i, h_j in [("Lambda2B", -1, -1), ("A_wedge_B", 1, -1)]:
    left = sp.diag(xi + (u - sp.Rational(1, 2)) * h_i, xi + (u - sp.Rational(1, 2)) * h_j)
    right = sp.diag(xi + (u + sp.Rational(1, 2)) * h_j, xi + (u + sp.Rational(1, 2)) * h_i)
    product = anti * left * (2*u*sp.eye(2) + flip) * right * anti
    eigenvalue = sp.factor((vector.T * product * vector)[0] / 2)
    if name == "Lambda2B":
        expected = (2*u-1)*(u-xi-sp.Rational(1, 2))*(u-xi+sp.Rational(1, 2))
        star_sign = 1
    else:
        expected = -(2*u-1)*(u+sp.Rational(1, 2)-xi)*(u+sp.Rational(1, 2)+xi)
        star_sign = -1
    assert sp.expand(eigenvalue-expected) == 0
    primitive = sp.cancel(eigenvalue / ((2*u-1)*(u+sp.Rational(1, 2)-xi)))
    assert sp.simplify(primitive.subs(xi, -sp.Rational(1, 2)) - star_sign*u) == 0
    results[name] = {"eigenvalue": str(eigenvalue), "primitive": str(primitive), "xi_minus_half": str(sp.simplify(primitive.subs(xi, -sp.Rational(1, 2))))}
results["passed"] = True
Path(__file__).with_name("verify_star_fusion_results.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
