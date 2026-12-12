#!/usr/bin/env python3
"""Exact unrestricted nine-entry constant corner for exterior-square N=5.

This verifies every entry of every spectral coefficient of the actual
100-by-100 fused reflection residual.  The complete quadratic coefficient
space is compared with the eight equations saying that M squared is scalar.
No inversion, numerical sampling, or coefficient ansatz is used.
"""
from pathlib import Path
from itertools import combinations, product
from time import perf_counter
import hashlib
import json
import math
import sympy as S
from sympy.polys.matrices import DomainMatrix


def bulk():
    edges = list(combinations(range(5), 2))
    index = {e: i for i, e in enumerate(edges)}
    d = len(edges)
    P = S.SparseMatrix(d*d, d*d,
                       {(j*d+i, i*d+j): 1 for i, j in product(range(d), repeat=2)})
    C = S.zeros(d*d)
    for four in combinations(range(5), 4):
        states = []
        for e in combinations(four, 2):
            f = tuple(a for a in four if a not in e)
            word = e+f
            sign = (-1)**sum(word[i] > word[j] for i in range(4) for j in range(i+1, 4))
            states.append((index[e]*d+index[f], sign))
        for (i, a), (j, b) in product(states, repeat=2):
            C[i, j] = a*b
    C = S.SparseMatrix(C)
    I = S.eye(d*d)
    assert P*C == C and C*P == C and C*C == 6*C
    return edges, [2*P, 2*I+P-C, I]


def polynomial_row(polynomial, variables, monomial_index):
    row = [S.Integer(0)]*len(monomial_index)
    for powers, value in S.Poly(S.expand(polynomial), *variables).terms():
        if not value:
            continue
        inds = [i for i, power in enumerate(powers) for _ in range(power)]
        assert len(inds) == 2
        row[monomial_index[tuple(inds)]] = value
    return row


def normalize(row):
    divisor = 0
    for value in row:
        divisor = math.gcd(divisor, abs(int(value)))
    if not divisor:
        return ()
    first = next(value for value in row if value)
    if first < 0:
        divisor = -divisor
    return tuple(int(value)//divisor for value in row)


def rref(rows):
    matrix = S.Matrix(rows)
    reduced, pivots = DomainMatrix.from_Matrix(matrix).convert_to(S.QQ).rref()
    return reduced.to_Matrix()[:len(pivots), :], list(pivots)


def matrix_entries(matrix):
    return [[int(i), int(j), str(value)]
            for (i, j), value in S.SparseMatrix(matrix).todok().items()]


def main():
    start = perf_counter()
    edges, R = bulk()
    d = len(edges)
    index = {e: i for i, e in enumerate(edges)}
    variables = S.symbols('m00 m01 m02 m10 m11 m12 m20 m21 m22')
    M = S.Matrix(3, 3, variables)
    iota = S.zeros(d, 3)
    pi = S.zeros(3, d)
    for j, s in enumerate((1, 2, 3)):
        iota[index[0, s], j] = 1
        # pi(e5 wedge es)=es, whereas the ordered basis uses es wedge e5.
        pi[j, index[s, 4]] = -1
    assert pi*iota == S.zeros(3)
    assert iota.T*iota == S.eye(3) and pi*pi.T == S.eye(3)
    K = iota*M*pi
    assert K*K == S.zeros(d)
    K1 = S.SparseMatrix(S.kronecker_product(K, S.eye(d)))
    K2 = S.SparseMatrix(S.kronecker_product(S.eye(d), K))
    P3 = S.SparseMatrix(9, 9,
                        {(j*3+i, i*3+j): 1 for i, j in product(range(3), repeat=2)})
    M2 = (M*M).applyfunc(S.expand)
    Q = (S.kronecker_product(M2, S.eye(3))
         - S.kronecker_product(S.eye(3), M2))*P3
    embedded = S.SparseMatrix(S.kronecker_product(iota, iota)*Q
                              * S.kronecker_product(pi, pi))
    monomials = sorted(list(combinations(range(9), 2))+[(i, i) for i in range(9)])
    monomial_index = {pair: i for i, pair in enumerate(monomials)}
    raw_rows = set()
    witnesses = {}
    counts = {}
    for p, q in product(range(3), repeat=2):
        residual = S.SparseMatrix(R[p]*K1*R[q]*K2-K2*R[q]*K1*R[p])
        factor = 2 if (p, q) == (1, 1) else 1 if (p, q) == (2, 1) else 0
        difference = S.SparseMatrix(residual-factor*embedded)
        assert all(S.expand(value) == 0 for value in difference.todok().values())
        count = 0
        for (i, j), value in residual.todok().items():
            value = S.expand(value)
            if not value:
                continue
            row = normalize(polynomial_row(value, variables, monomial_index))
            assert row
            raw_rows.add(row)
            witnesses.setdefault(row, {'x_degree': p, 'y_degree': q,
                                      'matrix_row': i, 'matrix_column': j,
                                      'entry': str(value)})
            count += 1
        counts[f'{p},{q}'] = count
        print('VERIFIED complete coefficient', p, q, 'nonzero entries', count, flush=True)
    raw_rows = sorted(raw_rows)
    reduced, pivots = rref(raw_rows)
    expected = [M2[i, j] for i, j in product(range(3), repeat=2) if i != j]
    expected += [M2[0, 0]-M2[1, 1], M2[0, 0]-M2[2, 2]]
    expected_rows = [polynomial_row(value, variables, monomial_index) for value in expected]
    expected_reduced, expected_pivots = rref(expected_rows)
    assert len(pivots) == len(expected_pivots) == 8
    assert pivots == expected_pivots and reduced == expected_reduced
    controls = []
    rank1 = S.zeros(3)
    rank1[0, 1] = 1
    for name, value, rank in [('zero', S.zeros(3), 0),
                               ('rank1_nilpotent', rank1, 1),
                               ('identity', S.eye(3), 3),
                               ('mixed_involution', S.diag(1, 1, -1), 3)]:
        mapping = dict(zip(variables, list(value)))
        assert all(polynomial.subs(mapping) == 0 for polynomial in expected)
        Kv = K.subs(mapping)
        assert Kv.rank() == value.rank() == rank
        assert all(S.expand(entry.subs(mapping)) == 0 for entry in embedded.todok().values())
        controls.append({'name': name, 'rank_M_equals_rank_K': rank,
                         'M': [[str(a) for a in value.row(i)] for i in range(3)],
                         'K_entries': matrix_entries(Kv),
                         'all_spectral_coefficients_zero_by_exact_residual_identity': True})
    bad = S.diag(1, 2, 3)
    bad_mapping = dict(zip(variables, list(bad)))
    assert any(polynomial.subs(bad_mapping) != 0 for polynomial in expected)
    assert any(S.expand(entry.subs(bad_mapping)) != 0 for entry in embedded.todok().values())
    result = {
        'N': 5,
        'basis_edges_one_based': [[a+1, b+1] for a, b in edges],
        'spectator_basis': ['e2', 'e3', 'e4'],
        'J': 'E15',
        'corner_convention': 'K(e5 wedge s)=e1 wedge M(s), and K is zero on all other summands',
        'all_nine_M_entries_independent': True,
        'variables': [str(v) for v in variables],
        'K_entries': matrix_entries(K),
        'K_squared_zero_identically': True,
        'rank_K_equals_rank_M_without_inversion': True,
        'full_reflection_residual': 'x*y*(x+2)*(iota tensor iota)*((M^2 tensor I3-I3 tensor M^2)*P3)*(pi tensor pi)',
        'all_nine_100_by_100_coefficient_identities_exactly_zero': True,
        'coefficient_nonzero_entry_counts': counts,
        'quadratic_monomials': [str(variables[i]*variables[j]) for i, j in monomials],
        'raw_normalized_quadratic_rows': [list(row) for row in raw_rows],
        'raw_entry_witnesses': [witnesses[row] for row in raw_rows],
        'complete_coefficient_space_rank': len(pivots),
        'expected_equations': [str(S.expand(value)) for value in expected],
        'exact_rref_rows': [[str(value) for value in reduced.row(i)] for i in range(len(pivots))],
        'rref_pivots': pivots,
        'complete_coefficient_ideal_equals_M_squared_scalar_ideal': True,
        'equivalence_uses_no_matrix_inverse_or_nonzero_minor': True,
        'possible_corner_ranks_over_C': [0, 1, 3],
        'rank_reason': 'If M^2=cI3 and c is nonzero, M is invertible. If c=0, image M lies in kernel M, so rank M is at most one. All ranks 0,1,3 occur.',
        'positive_controls': controls,
        'negative_control': {'M': 'diag(1,2,3)', 'reflection_residual_nonzero': True},
        'scope': 'Exact classification of constant numerical matrices in this entire nine-entry corner; global conjugacy reduction is a separate analytic theorem.',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'README_sha256': hashlib.sha256(Path(__file__).with_name('README.md').read_bytes()).hexdigest(),
        'runtime_seconds': round(perf_counter()-start, 6)
    }
    Path(__file__).with_name('compute_n5_corner_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print('PASS: complete quadratic coefficient space has rank8 and equals M^2 scalar', flush=True)
    print('PASS: complete 100x100 residual identity; ranks0,1,3 and negative control', flush=True)


if __name__ == '__main__':
    main()
