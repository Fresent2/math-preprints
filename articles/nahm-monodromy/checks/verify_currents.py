"""Exact finite Fourier identities (integer Gaussian coefficients, exactly representable).
The cutoff is on test labels, not on brackets of the infinite algebra.
"""
from fractions import Fraction
from itertools import product
import json


def bracket(i, j):
    return 2j * (i - j)


def frozen_pairing(q, f, g):
    return ((1j * g) ** 3 if f + g == 0 else 0) + bracket(f, g) * q.get(-(f + g), 0)


def witness_for_stabilizer():
    # k=e^(ir) solves P_q k=0 for q=-1/4+3e^(-2ir).
    # b uses twice the negative ordinary vector-field bracket.
    q = {0: -0.25, -2: 3}
    chi = {0: 2, 2: 0.5, -2: 0.5}
    def h(n):
        # A = chi/k.  [k,A exp(inr)]_standard.
        return {j + n: 1j * (j + n - 2) * a for j, a in chi.items()}
    result, vector = 0j, {}
    for n, factor in ((1, 5), (2, -4), (3, 1)):
        for i, ai in h(n).items():
            for j, aj in h(-n).items():
                scalar = factor * ai * aj
                result += scalar * frozen_pairing(q, i, j)
                vector[i+j] = vector.get(i+j, 0) + scalar * bracket(i, j)
    assert all(frozen_pairing(q, 1, j) == 0 for j in range(-9, 10))
    assert not any(vector.values()) and result == 540j
    return int(result.imag)


def main():
    q = {2: 3 + 1j, -2: 2 - 4j, 0: 4, 3: -1j}
    count = 0
    for i, j, k in product(range(-6, 7), repeat=3):
        cyc = ((i, j, k), (j, k, i), (k, i, j))
        assert sum(bracket(a, b) * bracket(a+b, c) for a,b,c in cyc) == 0
        assert sum(bracket(a, b) * frozen_pairing(q, a+b, c) for a,b,c in cyc) == 0
        count += 1
    assert bracket(1, 2)*frozen_pairing({}, 3, -3) == 54
    assert bracket(1, 2)*bracket(3, -3) == 24
    for m in range(1, 201):
        # Remove the common i to use strict rational arithmetic.
        assert -2*m + 2*Fraction(-1, m*m)*(-m**3) == 0
    print(json.dumps({"jacobi_triples_tested": count,
                      "nested_residue_vacuum_and_zero_mode": [54, 24],
                      "first_order_lift_modes": 200,
                      "general_stabilizer_scalar_in_units_of_i": witness_for_stabilizer(),
                      "passed": True}, indent=2))


if __name__ == "__main__":
    main()

