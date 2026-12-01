"""Exact regression checks for the finite-cell quantum DS and circle formulas.

Only Python's standard library is used. Written proofs in the article cover
arbitrary labels, levels, cell numbers, and finite commutative algebras.
"""
from fractions import Fraction as F
from itertools import product
import json


def central(k):
    return 1 - 6*k - F(6)/(k+2)


def sugawara(k):
    return 3*k/(k+2)


def defect(a, b):
    return central(a) + central(b) - central(a+b)


def check_levels():
    uniform_count = 0
    for n in range(2, 18):
        for j in range(-40, 41):
            k = F(j, 3)
            if k in (-2, -2*n):
                continue
            expected = (n-1)*(k*k-4*(n+1)*k-8*n)/((k+2)*(k+2*n))
            assert n*central(k/n)-central(k) == expected
            assert expected == n*sugawara(k/n)-sugawara(k)-2*(n-1)
            uniform_count += 1
    associative_count = 0
    for a, b, c in product([F(0), F(1, 8), F(-1, 7), F(5, 4)], repeat=3):
        assert defect(a, b) + defect(a+b, c) == defect(b, c) + defect(a, b+c)
        associative_count += 1
    return {"uniform": uniform_count, "associativity": associative_count}


def dot(v, w):
    return sum(a*b for a, b in zip(v, w))


def to_constraints(v):
    # First new generator is the sum. The remaining independent
    # generators may be taken as the original generators from site 1.
    return [sum(v), *v[1:]]


def to_dual_ghosts(v):
    return [v[0], *(vi-v[0] for vi in v[1:])]


def check_dual_basis():
    # Check A^t A^{-t}=I on every matrix coefficient. This tests equality
    # of the BRST current after basis change. Nilpotence uses regular e-e OPE.
    count = 0
    for n in range(2, 14):
        unit = [[int(i == j) for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                assert dot(to_constraints(unit[i]), to_dual_ghosts(unit[j])) == (i == j)
                count += 1
    return count


def edge(a, b, delta_b):
    return F(a+b, 2)*delta_b


def pairing(f, g):
    n = len(f)
    return sum(edge(f[i], f[(i+1) % n], g[(i+1) % n]-g[i]) for i in range(n))


def mul(f, g):
    return [x*y for x, y in zip(f, g)]


def difference(v):
    return [v[(i+1) % len(v)]-v[i] for i in range(len(v))]


def jacobi(f, g, h):
    return pairing(mul(f, g), h) + pairing(mul(g, h), f) + pairing(mul(h, f), g)


def check_winding():
    count = 0
    for n in range(2, 10):
        basis = [[int(i == j) for j in range(n)] for i in range(n)]
        for f, g in product(basis, repeat=2):
            assert pairing(f, g) == -pairing(g, f)
        for f, g, h in product(basis, repeat=3):
            ds = zip(difference(f), difference(g), difference(h))
            assert jacobi(f, g, h) == F(sum(x*y*z for x,y,z in ds), 2)
            count += 1
    witness = [0, 1, 3]
    assert jacobi(witness, witness, witness) == -9
    # Four sample points have u=(1,i,-1,-i). Resolve into real and
    # imaginary integer vectors; report the exact imaginary pairing.
    x, y = [1,0,-1,0], [0,1,0,-1]
    real = pairing(x,x) + pairing(y,y)
    imag = pairing(x,y) - pairing(y,x)
    assert real == 0 and imag == 4
    return {"basis_triples": count, "three_point_defect": -9,
            "four_point_winding_imag": int(imag)}


if __name__ == "__main__":
    report = {"levels": check_levels(), "dual_ghost_matrix_entries": check_dual_basis(),
              "periodic_grid": check_winding(), "passed": True}
    print(json.dumps(report, indent=2))
