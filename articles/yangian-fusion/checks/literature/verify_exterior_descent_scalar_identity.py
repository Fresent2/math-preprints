#!/usr/bin/env python3
"""Exact scalar and spin-weight certificate for all-degree exterior descent.

The generic rational identity is symbolic in both s and q.  The finite
product checks are convention checks, not a replacement for that identity.
No matrix dimension or numerical floating point is used.
"""
from pathlib import Path
import json
import sympy as sp


def main():
    s, q = sp.symbols("s q")
    wm = q / (2 * (2 * q + 1))
    w0 = sp.Rational(1, 2)
    wp = (q + 1) / (2 * (2 * q + 1))
    weighted = wm * (s + q) / (s - q) + w0 + wp * (s - q - 1) / (s + q + 1)
    target = s**2 / ((s - q) * (s + q + 1))
    assert sp.cancel(weighted - target) == 0
    assert sp.cancel(wm + w0 + wp - 1) == 0

    # In the spin-one half, parity excludes total spin q.  The remaining
    # two weights are uniquely fixed by norm and quadratic Casimir.
    wminus, wplus = sp.symbols("wminus wplus")
    solved = sp.solve(
        [wminus + wplus - 1,
         q * (q - 1) * wminus + (q + 1) * (q + 2) * wplus - q * (q + 1) - 2],
        [wminus, wplus], dict=True,
    )[0]
    assert sp.cancel(solved[wminus] / 2 - wm) == 0
    assert sp.cancel(solved[wplus] / 2 - wp) == 0

    def poly(k, r, z):
        return sp.prod(z - j for j in range(1, r + 1)) * sp.prod(
            z + j for j in range(r + 1, k + 1))

    checked = []
    for k in range(1, 11):
        for r in range(k):
            lhs = sp.Rational(1, 2) * poly(k, r, s)
            lhs += sp.Rational(r + 1, 2 * (2 * r + 1)) * poly(k, r + 1, s)
            if r:
                lhs += sp.Rational(r, 2 * (2 * r + 1)) * poly(k, r - 1, s)
            assert sp.expand(lhs - s * poly(k - 1, r, s + 1)) == 0
            assert sp.expand(poly(k, r, s) - (s + k) * poly(k - 1, r, s)) == 0
            checked.append([k, r])

    data = {
        "certificate": "symbolic identity in Q(s,q) and independent Casimir-weight solution",
        "generic_difference": str(sp.cancel(weighted - target)),
        "weighted_ratio": str(sp.factor(weighted)),
        "weights": [str(wm), str(w0), str(wp)],
        "spin_one_weights": {str(k): str(v) for k, v in solved.items()},
        "finite_product_convention_checks": checked,
        "finite_product_checks_passed": True,
        "scope": "The full residual follows from the separate all-degree occupation-count and skew-Howe argument; this script certifies its scalar algebra.",
    }
    path = Path(__file__).with_name("exterior_descent_scalar_identity_results.json")
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"generic_identity": True, "casimir_weights": True,
                      "finite_checks": len(checked), "output": str(path)}))


if __name__ == "__main__":
    main()
