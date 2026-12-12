#!/usr/bin/env python3
"""Exact ranks of every nilpotent power in the fixed-boundary exceptions.

The matrix calculation uses explicit monomial or exterior bases.
The independent prediction uses the sl_2 weight generating function.
Requires Python 3 and SymPy; no floating-point arithmetic or external data.
"""

from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import comb
from pathlib import Path
import json

import sympy as sp


def power_dimension(dimension, degree, exterior):
    if degree < 0:
        return 0
    if exterior:
        return comb(dimension, degree) if degree <= dimension else 0
    if dimension == 0:
        return int(degree == 0)
    return comb(dimension + degree - 1, degree)


def explicit_nilpotent(n, r, k, exterior):
    iterator = combinations if exterior else combinations_with_replacement
    words = list(iterator(range(n), k))
    index = {word: i for i, word in enumerate(words)}
    entries = {}
    for column, word in enumerate(words):
        for a in range(r):
            b = r + a
            if b not in word or (exterior and a in word):
                continue
            output = list(word)
            output[output.index(b)] = a
            if exterior:
                inversions = sum(
                    output[i] > output[j]
                    for i in range(k) for j in range(i + 1, k)
                )
                coefficient = (-1) ** inversions
            else:
                coefficient = word.count(b)
            row = index[tuple(sorted(output))]
            entries[row, column] = entries.get((row, column), 0) + coefficient
    return words, sp.SparseMatrix(len(words), len(words), entries)


def weight_character(n, r, k, exterior):
    """Coefficient of t^k in the stated exterior/symmetric generating function."""
    spectator = n - 2 * r
    weights = Counter()
    for a in range(k + 1):
        for b in range(k + 1 - a):
            c = k - a - b
            multiplicity = (
                power_dimension(r, a, exterior)
                * power_dimension(r, b, exterior)
                * power_dimension(spectator, c, exterior)
            )
            weights[a - b] += multiplicity
    return {weight: value for weight, value in weights.items() if value}


def check_case(n, r, k, exterior):
    words, d = explicit_nilpotent(n, r, k, exterior)
    weights = weight_character(n, r, k, exterior)
    assert sum(weights.values()) == len(words)
    assert all(weights.get(-weight, 0) == value for weight, value in weights.items())
    highest = {
        ell: weights.get(ell, 0) - weights.get(ell + 2, 0)
        for ell in range(k + 1)
    }
    highest = {ell: value for ell, value in highest.items() if value}
    assert all(value > 0 for value in highest.values())
    assert sum((ell + 1) * value for ell, value in highest.items()) == len(words)

    maximum = min(r, k, n - k) if exterior else k
    direct_ranks = []
    character_ranks = []
    current = sp.eye(len(words))
    for j in range(maximum + 2):
        direct = current.rank()
        predicted = sum(
            multiplicity * max(ell + 1 - j, 0)
            for ell, multiplicity in highest.items()
        )
        assert direct == predicted
        direct_ranks.append(direct)
        character_ranks.append(predicted)
        current = sp.SparseMatrix(current * d)

    if exterior and r <= k <= n - r:
        corner = comb(n - 2 * r, k - r)
        generic_ranks = list(range(corner + 1))
    else:
        generic_ranks = [0, direct_ranks[maximum]]
    sigma = -1 if exterior else 1
    exceptions = [
        {
            "v": str(sp.Rational(sigma * j, 2)),
            "extra_power": j,
            "extra_rank": direct_ranks[j],
            "complete_rank_set": sorted(set(generic_ranks + [direct_ranks[j]])),
        }
        for j in range(maximum)
    ]
    row = {
        "N": n,
        "rank_J": r,
        "degree": k,
        "kind": "exterior" if exterior else "symmetric",
        "dimension": len(words),
        "highest_weight_multiplicities": highest,
        "nilpotency_index": maximum + 1,
        "matrix_ranks_D_power": direct_ranks,
        "character_ranks_D_power": character_ranks,
        "generic_meromorphic_rank_set": generic_ranks,
        "isolated_fixed_parameter_exceptions": exceptions,
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    rows = [
        check_case(6, 2, 3, True),
        check_case(4, 2, 3, False),
    ]
    target = Path(__file__).with_name("exceptional_rank_formula_results.json")
    target.write_text(
        json.dumps({"all_exact_checks_passed": True, "cases": rows}, indent=2) + "\n"
    )
    print("ALL EXCEPTIONAL RANK FORMULA CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
