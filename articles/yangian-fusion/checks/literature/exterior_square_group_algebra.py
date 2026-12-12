#!/usr/bin/env python3
"""Universal four-vector exterior fusion certificate in Q[s][S_4].

This checks an identity in the group algebra itself, rather than sampling a
matrix representation. It therefore proves the bulk formula for every N.
Permutation multiplication means composition from right to left.
"""

from itertools import permutations
import json
from pathlib import Path
import sympy as sp

s = sp.symbols("s")
perms = list(permutations(range(4)))
identity = tuple(range(4))


def compose(p, q):
    return tuple(p[q[i]] for i in range(4))


def transposition(i, j):
    p = list(identity)
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def sign(p):
    return (-1) ** sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4))


def clean(a):
    return {p: c for p, c0 in a.items() if (c := sp.expand(c0)) != 0}


def add(*terms):
    result = {}
    for a in terms:
        for p, c in a.items():
            result[p] = result.get(p, 0) + c
    return clean(result)


def scale(c, a):
    return clean({p: c * x for p, x in a.items()})


def mul(a, b):
    result = {}
    for p, c in a.items():
        for q, d in b.items():
            r = compose(p, q)
            result[r] = result.get(r, 0) + c * d
    return clean(result)


unit = {identity: sp.Integer(1)}
e = scale(
    sp.Rational(1, 4),
    mul(
        add(unit, {transposition(0, 1): -1}),
        add(unit, {transposition(2, 3): -1}),
    ),
)
antisym4 = {p: sp.Rational(sign(p), 24) for p in perms}
block_flip = {(2, 3, 0, 1): sp.Integer(1)}

assert mul(e, e) == e
assert mul(e, antisym4) == antisym4 == mul(antisym4, e)

# Actual crossing of strings (a,a+1) and (b,b+1), with s=b-a:
# R14(s+1) R13(s) R24(s) R23(s-1), acting on the right exterior image.
raw_e = e
for i, j, delta in [(1, 2, -1), (1, 3, 0), (0, 2, 0), (0, 3, 1)]:
    raw_e = mul(add(scale(s + delta, unit), {transposition(i, j): 1}), raw_e)

primitive_corner = add(
    scale(s + 2, add(scale(s, e), mul(block_flip, e))),
    scale(-6 * s, antisym4),
)
expected = scale(s * (s - 1), primitive_corner)
residual = add(raw_e, scale(-1, expected))
invariance_residual = add(raw_e, scale(-1, mul(e, raw_e)))
assert not residual
assert not invariance_residual

report = {
    "algebra": "Q[s][S4]",
    "projector": "e=(1-(12))(1-(34))/4",
    "word": "R14(s+1) R13(s) R24(s) R23(s-1)",
    "verified_identity": "word*e=s*(s-1)*[(s+2)*(s*e+(13)(24)*e)-6*s*A4]",
    "A4": "total antisymmetrizer (1/24) sum sign(p)*p",
    "group_basis_size": len(perms),
    "all_24_coefficient_residuals_zero": not residual,
    "right_exterior_image_invariant": not invariance_residual,
    "primitive_bulk_formula": "R_WW(s)=(s+2)(s I+P_WW)-6s Pi_Lambda4",
    "range": "All N; for N>=4 this polynomial has no common scalar factor. For N=3, Pi_Lambda4=0 and a scalar (s+2) can also be removed.",
    "raw_group_coefficients": [
        {"permutation_0_based": list(p), "coefficient": str(sp.factor(raw_e.get(p, 0)))}
        for p in perms
    ],
}
target = Path(__file__).with_name("exterior_square_group_algebra_results.json")
target.write_text(json.dumps(report, indent=2) + "\n")
print("All 24 group-algebra coefficients vanish; the all-N fusion identity is proved.")
