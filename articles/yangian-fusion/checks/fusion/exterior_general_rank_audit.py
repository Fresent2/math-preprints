#!/usr/bin/env python3
"""Independent exact full-entry audit for square-zero exterior partners.

No support or polynomial ansatz is imposed on the unknown matrix T(v).
The first mixed-equation coefficient is solved on all d^2 entries; the
remaining coefficient is then solved over Q(v).  CAR identities and the
proposed complete families are checked separately.  Python 3 + SymPy only.
"""
from itertools import combinations, product
from math import comb, factorial, gcd
from pathlib import Path
from time import perf_counter
import json
import sympy as S
from sympy.polys.matrices import DomainMatrix

v = S.symbols('v')


def exterior(n, k):
    words = list(combinations(range(n), k))
    index = {w: i for i, w in enumerate(words)}
    d = len(words)
    rho = {}
    # Direct creation/annihilation definition, independent of fusion helpers.
    for i, j in product(range(n), repeat=2):
        out = {}
        for col, word in enumerate(words):
            if j not in word:
                continue
            annihilation_position = word.index(j)
            remainder = [a for a in word if a != j]
            if i in remainder:
                continue
            creation_position = sum(a < i for a in remainder)
            row = index[tuple(sorted(remainder + [i]))]
            out[row, col] = (-1) ** (annihilation_position + creation_position)
        rho[i, j] = S.SparseMatrix(d, d, out)
    return words, index, rho


def iszero(M):
    return all(S.expand(q) == 0 for q in M.todok().values())


def commutator_rows(K):
    """Sparse exact coefficient rows of [K,T], row-major unknown entries."""
    d = K.rows
    rows = {}
    for (i, a), value in K.todok().items():
        for j in range(d):
            row = rows.setdefault(i*d+j, {})
            row[a*d+j] = row.get(a*d+j, 0) + int(value)
        for j in range(d):
            row = rows.setdefault(j*d+a, {})
            row[j*d+i] = row.get(j*d+i, 0) - int(value)
    normalized = []
    for row in rows.values():
        entries = sorted((j, q) for j, q in row.items() if q)
        if not entries:
            continue
        div = 0
        for _, q in entries:
            div = gcd(div, abs(q))
        if entries[0][1] < 0:
            div = -div
        normalized.append(tuple((j, q//div) for j, q in entries))
    return normalized


def sparse_nullspace(rows, columns):
    data = {(i, j): q for i, row in enumerate(rows) for j, q in row}
    matrix = S.SparseMatrix(len(rows), columns, data)
    result = DomainMatrix.from_Matrix(matrix).convert_to(S.QQ).nullspace().to_Matrix()
    return [S.Matrix(result[i, :]).T for i in range(result.rows)]


def matrix_entries(T):
    return [[int(i), int(j), str(q)] for (i, j), q in sorted(T.todok().items())]


def sl2_exterior_ranks(n, k, r, m):
    """Character proof data: H=n_A-n_B and D raises H by two."""
    weights = {}
    for a in range(r+1):
        for b in range(r+1):
            c = k-a-b
            if 0 <= c <= n-2*r:
                weights[a-b] = weights.get(a-b,0) + comb(r,a)*comb(r,b)*comb(n-2*r,c)
    highest = {ell:weights.get(ell,0)-weights.get(ell+2,0) for ell in range(m+1)}
    assert all(q >= 0 for q in highest.values())
    assert sum(q*(ell+1) for ell,q in highest.items()) == comb(n,k)
    ranks = [sum(q*max(ell+1-j,0) for ell,q in highest.items()) for j in range(m+1)]
    return weights, highest, ranks


def candidate_family(n, k, r, words, index, D):
    """Piecewise formula to compare with the unrestricted solve, not used in it."""
    d = len(words)
    if k < r:
        return [S.SparseMatrix(D**k/factorial(k))], 'lower', comb(r, k)
    if k > n-r:
        m = n-k
        return [S.SparseMatrix(D**m/factorial(m))], 'upper', comb(r, m)
    spectator = list(combinations(range(2*r, n), k-r))
    candidates = []
    for left, right in product(spectator, repeat=2):
        row = index[tuple(range(r)) + left]
        col = index[tuple(range(r, 2*r)) + right]
        candidates.append(S.SparseMatrix(d, d, {(row, col): 1}))
    return candidates, 'middle', len(spectator)


def audit(n, k, r):
    started = perf_counter()
    words, index, rho = exterior(n, k)
    d = len(words)
    Z = S.SparseMatrix(d, d, {})
    D = sum((rho[i, r+i] for i in range(r)), Z)
    nA = sum((rho[i, i] for i in range(r)), Z)
    nB = sum((rho[r+i, r+i] for i in range(r)), Z)
    identity = S.eye(d)
    Y = [rho[i, r+j] for i, j in product(range(r), repeat=2)]

    # Joint-kernel and coinvariant CAR Laplacians, with ordinary positive
    # definite orthonormal wedge basis.  This checks exact operators, not ranks.
    assert iszero(sum((Q.T*Q for Q in Y), Z) - (r*identity-nA)*nB)
    assert iszero(sum((Q*Q.T for Q in Y), Z) - nA*(r*identity-nB))

    anti, left, right, double = {}, {}, {}, {}
    comm_rows = set()
    for p, q in product(range(n), repeat=2):
        left[p, q] = rho[q, r+p] if p < r else Z       # J Omega
        right[p, q] = rho[q-r, p] if r <= q < 2*r else Z # Omega J
        anti[p, q] = left[p, q] + right[p, q]
        comm_rows.update(commutator_rows(anti[p, q]))
        direct = sum((rho[i, p]*rho[q, r+i] for i in range(r)), Z)
        car_formula = (D if p == q else Z) - D*rho[q, p] + right[p, q]
        assert iszero(direct-car_formula)
        double[p, q] = direct

    rows = sorted(comm_rows)
    vectors = sparse_nullspace(rows, d*d)
    centralizer = [S.SparseMatrix(d, d, list(t)) for t in vectors]
    print(f'N={n}, r={r}, k={k}: full {d*d}-entry first system '
          f'{len(rows)} rows, centralizer dimension {len(centralizer)}', flush=True)

    # Entire remaining coefficient pencil, no assumptions about T(v).
    residual_columns = []
    for T in centralizer:
        column = {}
        for p, q in product(range(n), repeat=2):
            H = double[p, q]*T-T*double[p, q] - 2*v*(left[p, q]*T-T*right[p, q])
            for (i, j), value in H.todok().items():
                value = S.expand(value)
                if value != 0:
                    column[p, q, i, j] = value
        residual_columns.append(column)
    support = sorted(set().union(*(set(c) for c in residual_columns)))
    raw_rows = {tuple(c.get(key, 0) for c in residual_columns) for key in support}
    pencil = S.Matrix(sorted(raw_rows, key=str))
    if not raw_rows:
        pencil = S.zeros(0, len(centralizer))
    field = S.QQ.frac_field(v)
    nullrows = DomainMatrix.from_Matrix(pencil).convert_to(field).nullspace().to_Matrix()
    solutions = []
    for a in range(nullrows.rows):
        T = sum((nullrows[a, b]*centralizer[b] for b in range(len(centralizer))), Z)
        solutions.append(S.SparseMatrix(T.applyfunc(S.cancel)))

    candidates, branch, predicted_max_rank = candidate_family(n, k, r, words, index, D)
    assert len(solutions) == len(candidates)
    all_columns = [S.Matrix(list(T)) for T in candidates + solutions]
    span_rank = S.Matrix.hstack(*all_columns).rank()
    assert span_rank == len(candidates)
    assert S.Matrix.hstack(*(S.Matrix(list(T)) for T in candidates)).rank() == len(candidates)
    if branch == 'middle':
        full_rank_example = sum((candidates[i*(predicted_max_rank+1)]
                                 for i in range(predicted_max_rank)), Z)
    else:
        full_rank_example = candidates[0]
    assert full_rank_example.rank() == predicted_max_rank
    assert iszero(full_rank_example*full_rank_example)

    # Complete first commutant, independently obtained above from every entry:
    # the generic corner plus the strictly lower powers of the transfer D.
    m = min(r, k, n-k)
    lower_powers = [S.SparseMatrix(D**j) for j in range(m)]
    commutant_formula = candidates + lower_powers
    assert len(centralizer) == len(commutant_formula)
    assert S.Matrix.hstack(*(S.Matrix(list(T)) for T in commutant_formula)).rank() == len(centralizer)
    for T in commutant_formula:
        for K in anti.values():
            assert iszero(K*T-T*K)

    # Universal oscillator residual on every D^j, including the highest power.
    for j in range(m+1):
        T = S.SparseMatrix(D**j)
        Q_diagonal_sum = Z
        for p, q in product(range(n), repeat=2):
            Q = left[p, q]*T-T*right[p, q]
            assert iszero(double[p, q]*T-T*double[p, q] + j*Q)
            if p == q and p < r:
                Q_diagonal_sum += Q
        assert iszero(Q_diagonal_sum-D**(j+1))

    exceptional_spans = []
    for j in range(m):
        value = -S.Rational(j, 2)
        fixed = DomainMatrix.from_Matrix(pencil.subs(v, value)).convert_to(S.QQ).nullspace().to_Matrix()
        assert fixed.rows == len(candidates)+1
        fixed_solutions = [sum((fixed[a,b]*centralizer[b] for b in range(len(centralizer))), Z)
                           for a in range(fixed.rows)]
        predicted = candidates + [lower_powers[j]]
        assert S.Matrix.hstack(*(S.Matrix(list(T)) for T in predicted+fixed_solutions)).rank() == len(predicted)
        exceptional_spans.append({'v':str(value),'additional_power':j,
                                  'full_dimension':fixed.rows,'entire_span_verified':True})

    weights, highest, predicted_power_ranks = sl2_exterior_ranks(n,k,r,m)
    actual_power_ranks = [int((D**j).rank()) for j in range(m+1)]
    assert actual_power_ranks == predicted_power_ranks

    # Arbitrary symbolic corner perturbations retain rank D^j whenever the
    # D^j coefficient is nonzero.  Verify explicit inverse factorizations,
    # stronger than a finite collection of randomly chosen spectator matrices.
    if branch == 'middle':
        spectator = list(combinations(range(2*r,n),k-r))
        symbols = S.symbols('M0:'+str(len(candidates)))
        corner = sum((z*T for z,T in zip(symbols,candidates)), Z)
        M0 = Z.copy()
        for z,(left_s,right_s) in zip(symbols,product(spectator,repeat=2)):
            row=index[tuple(range(r,2*r))+left_s]
            col=index[tuple(range(r,2*r))+right_s]
            M0[row,col]=z
        assert iszero(D**r*M0/factorial(r)-corner)
        for j in range(r):
            correction=S.SparseMatrix(D**(r-j)*M0/factorial(r))
            assert iszero(correction*correction)
            assert iszero(D**j*correction-corner)
            assert iszero((D**j+corner)*(identity-correction)-D**j)
            assert iszero((identity+correction)*(identity-correction)-identity)
    else:
        z=S.symbols('f')
        corner=z*D**m
        for j in range(m):
            correction=z*D**(m-j)
            inverse=sum(((-correction)**ell for ell in range(m+1)), Z)
            assert iszero((identity+correction)*inverse-identity)
            assert iszero((D**j+corner)*inverse-D**j)

    # Every proposed basis operator satisfies every coefficient identically in
    # v, including off-block equations and both annihilator conditions.
    for T in candidates:
        assert iszero(D*T) and iszero(T*D)
        for Q in Y:
            assert iszero(Q*T) and iszero(T*Q)
        for p, q in product(range(n), repeat=2):
            assert iszero(anti[p, q]*T-T*anti[p, q])
            assert iszero(left[p, q]*T-T*right[p, q])
            assert iszero(double[p, q]*T-T*double[p, q])
            assert iszero(double[p, q]*T-T*double[p, q] -
                          2*v*(left[p, q]*T-T*right[p, q]))

    # Record one exact maximal minor; it also supplies a specialization that
    # independently bounds the dimension and identifies possible jump points.
    _, pivot_columns = pencil.rref()
    independent = pencil[:, list(pivot_columns)]
    _, pivot_rows = independent.T.rref()
    minor = S.factor(independent[list(pivot_rows), :].det()) if pivot_columns else S.Integer(1)
    assert len(centralizer)-len(pivot_columns) == len(candidates)
    exceptional = [{'v': str(z), 'full_nullity': len(centralizer)-pencil.subs(v, z).rank()}
                   for z in S.solve(minor, v)]
    elapsed = perf_counter()-started
    print(f'  PASS: rational nullity={len(solutions)}, branch={branch}, '
          f'maximum rank={predicted_max_rank}, minor={minor}, {elapsed:.3f}s', flush=True)
    return {
        'N': n, 'rank_J': r, 'k': k, 'wedge_dimension': d,
        'unrestricted_unknown_entries': d*d, 'first_equation_distinct_rows': len(rows),
        'first_centralizer_dimension': len(centralizer),
        'entire_first_commutant_formula_verified': True,
        'remaining_pencil_distinct_rows': pencil.rows,
        'generic_partner_dimension': len(solutions), 'formula_branch': branch,
        'maximum_partner_rank': predicted_max_rank,
        'maximum_rank_achieving_example_verified': True,
        'candidate_basis_entries': [matrix_entries(T) for T in candidates],
        'CAR_double_Omega_identity': True, 'CAR_joint_kernel_laplacians': True,
        'full_all_v_residuals_zero': True, 'unrestricted_span_equals_formula': True,
        'selected_maximal_minor': str(minor), 'minor_rows': list(pivot_rows),
        'minor_columns': list(pivot_columns), 'exceptional_specializations': exceptional,
        'entire_exceptional_solution_spaces': exceptional_spans,
        'power_residual_identity':'[Omega J Omega,D^j]-2v Q_j=-(j+2v) Q_j; sum_A(Q_j)_pp=D^(j+1)',
        'sl2_weight_multiplicities': {str(a):int(b) for a,b in sorted(weights.items())},
        'sl2_highest_weight_multiplicities': {str(a):int(b) for a,b in sorted(highest.items())},
        'transfer_power_ranks':actual_power_ranks,
        'arbitrary_symbolic_corner_perturbation_rank_factorization':True,
        'runtime_seconds': round(elapsed, 6)
    }


def iterated_corner_audit():
    """Exact N6,r2,k3 cubic bulk blocks, using SymPy sparse integers only."""
    words, index, rho = exterior(6, 3)
    d = len(words)
    dim = d*d
    C = sum((S.kronecker_product(rho[i,j], rho[j,i])
             for i,j in product(range(6), repeat=2)), S.zeros(dim))
    C = S.SparseMatrix(C)
    I = S.eye(dim)
    C2, C3 = C*C, C*C*C
    coefficients = [(C3+8*C2-9*C-36*I)/6, (C2+6*C-5*I)/2, C+3*I, I]
    a = [index[tuple((0,1,j))] for j in (4,5)]
    b = [index[tuple((2,3,j))] for j in (4,5)]
    aa = [i*d+j for i in a for j in a]
    bb = [i*d+j for i in b for j in b]
    ab = [i*d+j for i in a for j in b]
    ba = [i*d+j for i in b for j in a]
    P = S.SparseMatrix(4,4,{(j*2+i,i*2+j):1 for i,j in product(range(2),repeat=2)})
    I4 = S.eye(4)
    outer = [6*P, 6*I4+5*P, 5*I4+P, I4]
    middle = [S.zeros(4), 2*I4+P, 3*I4+P, I4]
    for z, coefficient in enumerate(coefficients):
        assert iszero(coefficient.extract(aa,aa)-outer[z])
        assert iszero(coefficient.extract(bb,bb)-outer[z])
        assert iszero(coefficient.extract(ab,ab)-middle[z])
        assert iszero(coefficient.extract(ba,ba)-middle[z])
        outside_a = sorted(set(range(dim))-set(aa))
        outside_b = sorted(set(range(dim))-set(bb))
        assert iszero(coefficient.extract(outside_a,aa))
        assert iszero(coefficient.extract(outside_b,bb))
    print('PASS N6,r2,k3 iterated corners, all four polynomial coefficients', flush=True)
    return {'N':6,'rank_J':2,'k':3,
            'outer':'(s+3)(s+2)[s I+P_2]',
            'middle':'s(s+1)[(s+2) I+P_2]',
            'full_residual_prefactor':'(u+v)(u+v+1)(u-v+3)(u-v+2)',
            'lower_spectral_variables':['u+1','v+1'],
            'all_polynomial_coefficients_verified':True}


def main():
    started = perf_counter()
    rows = [audit(*params) for params in
            [(6,2,2),(6,3,2),(6,4,2),(6,3,3),(6,1,2),(6,5,2),
             (7,3,2),(8,4,3)]]
    corner = iterated_corner_audit()
    result = {'cases':rows,'iterated_self_reflection_corner':corner,
              'convention':'A indices 0..r-1, B indices r..2r-1, S indices 2r..N-1; J b_i=a_i',
              'total_runtime_seconds':round(perf_counter()-started,6),
              'all_checks_passed':True}
    Path(__file__).with_name('exterior_general_rank_audit_results.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print('ALL GENERAL-RANK EXTERIOR AUDITS PASSED', flush=True)


if __name__ == '__main__':
    main()
