#!/usr/bin/env python3
"""Full constant diagonal reflection coefficient ideal for exterior squares.

All independent x=u-v,y=u+v coefficients are retained.  The unknowns are
every diagonal entry k_ij of K on Lambda^2 C^N.  No sign ansatz is used in
forming or row-reducing the homogeneous quadratic coefficient ideal.
"""
from itertools import combinations,combinations_with_replacement,product
from math import gcd
from pathlib import Path
from time import perf_counter
import json
import sympy as S
from sympy.polys.matrices import DomainMatrix


def bulk_coefficients(n):
    edges=list(combinations(range(n),2));index={e:i for i,e in enumerate(edges)}
    d=len(edges);D=d*d
    eye={(i,i):1 for i in range(D)}
    perm={(j*d+i,i*d+j):1 for i,j in product(range(d),repeat=2)}
    C={}
    for four in combinations(range(n),4):
        states=[]
        for first in combinations(four,2):
            second=tuple(x for x in four if x not in first)
            word=first+second
            sign=(-1)**sum(word[a]>word[b] for a in range(4) for b in range(a+1,4))
            states.append((index[first]*d+index[second],sign))
        for (i,a),(j,b) in product(states,repeat=2):C[i,j]=a*b
    r0={key:2*value for key,value in perm.items()}
    r1={}
    for data,mult in [(eye,2),(perm,1),(C,-1)]:
        for key,value in data.items():r1[key]=r1.get(key,0)+mult*value
    r1={key:value for key,value in r1.items() if value}
    return edges,[r0,r1,eye],C


def normalize(row):
    entries=sorted((key,value) for key,value in row.items() if value)
    if not entries:return ()
    div=0
    for _,value in entries:div=gcd(div,abs(value))
    if entries[0][1]<0:div=-div
    return tuple((key,value//div) for key,value in entries)


def residual_rows(d,coefficients):
    dim=d*d;rows=[]
    for R in coefficients:
        ri=[[] for _ in range(dim)]
        for (i,j),a in R.items():ri[i].append((j,a))
        rows.append(ri)
    monomials=list(combinations(range(d),2))+[(i,i) for i in range(d)]
    monomials=sorted(monomials);mi={q:i for i,q in enumerate(monomials)}
    equations=set();counts={};witness={}
    for p,q in product(range(3),repeat=2):
        residual={}
        for i in range(dim):
            for ell,a in rows[p][i]:
                for j,b in rows[q][ell]:
                    mon=mi[tuple(sorted((ell//d,j%d)))]
                    value=residual.setdefault((i,j),{})
                    value[mon]=value.get(mon,0)+a*b
            for ell,a in rows[q][i]:
                for j,b in rows[p][ell]:
                    mon=mi[tuple(sorted((i%d,ell//d)))]
                    value=residual.setdefault((i,j),{})
                    value[mon]=value.get(mon,0)-a*b
        count=0
        for key,value in residual.items():
            row=normalize(value)
            if row:
                count+=1;equations.add(row)
                witness.setdefault(row,{'x_degree':p,'y_degree':q,'row':key[0],'column':key[1]})
        counts[f'{p},{q}']=count
    return monomials,sorted(equations),counts,witness


def row_reduce(rows,cols):
    mat=S.SparseMatrix(len(rows),cols,{(i,j):a for i,row in enumerate(rows) for j,a in row})
    red,pivots=DomainMatrix.from_Matrix(mat).convert_to(S.QQ).rref()
    red=red.to_Matrix()[:len(pivots),:]
    return red,list(pivots)


def polynomial(row,monomials,z):
    return S.Add(*(value*z[monomials[j][0]]*z[monomials[j][1]]
                   for j,value in enumerate(row) if value))


def membership(poly_coeffs,red,pivots):
    residual=list(poly_coeffs);multipliers=[]
    for i,pivot in enumerate(pivots):
        c=residual[pivot];multipliers.append(c)
        if c:
            for j in range(len(residual)):residual[j]-=c*red[i,j]
    return not any(residual),multipliers


def structured_generators(n,edges,z,monomials):
    index={e:i for i,e in enumerate(edges)};mi={q:i for i,q in enumerate(monomials)}
    polynomials=[z[i]**2-z[0]**2 for i in range(1,len(z))]
    for four in combinations(range(n),4):
        local=[index[e] for e in combinations(four,2)]
        complement={i:index[tuple(q for q in four if q not in edges[i])] for i in local}
        tau=sum(z[i] for i in local)
        for i,j in combinations(local,2):
            polynomials.extend([
                z[i]*z[complement[j]]-z[complement[i]]*z[j],
                z[i]*z[complement[i]]-z[j]*z[complement[j]],
                tau*(z[i]-z[j])])
    rows=set()
    for polynomial_ in polynomials:
        row={}
        for exponents,value in S.Poly(polynomial_,*z).terms():
            indices=[i for i,power in enumerate(exponents) for _ in range(power)]
            if not value:continue
            assert len(indices)==2
            row[mi[tuple(indices)]]=int(value)
        normalized=normalize(row)
        if normalized:rows.add(normalized)
    return sorted(rows)


def cubic_certificate(linear,red,monomials):
    """Write ell^3 explicitly as sum c_ij z_j g_i for original quadrics g_i."""
    d=max(max(q) for q in monomials)+1
    triples=list(combinations_with_replacement(range(d),3));ti={q:i for i,q in enumerate(triples)}
    columns={}
    for i in range(red.rows):
        for j in range(d):
            for mon,value in enumerate(red[i,:]):
                if value:
                    row=ti[tuple(sorted(monomials[mon]+(j,)))]
                    columns[row,i*d+j]=columns.get((row,i*d+j),0)+value
    matrix=S.SparseMatrix(len(triples),red.rows*d,columns)
    target=S.zeros(len(triples),1)
    for (i,a),(j,b),(k,c) in product(linear.items(),repeat=3):
        target[ti[tuple(sorted((i,j,k)))]]+=a*b*c
    coefficients,parameters=matrix.gauss_jordan_solve(target)
    coefficients=coefficients.subs({q:0 for q in parameters})
    assert matrix*coefficients==target
    return [{'quadratic_generator':i//d,'multiplying_variable':i%d,'coefficient':str(value)}
            for i,value in enumerate(coefficients) if value]


def main_case(n):
    start=perf_counter();edges,R,C=bulk_coefficients(n);d=len(edges)
    monomials,eqs,counts,witness=residual_rows(d,R)
    red,pivots=row_reduce(eqs,len(monomials))
    z=S.symbols(' '.join('k'+str(i+1)+str(j+1) for i,j in edges))
    if not isinstance(z,tuple):z=(z,)
    equations=[S.factor(polynomial(list(red[i,:]),monomials,z)) for i in range(red.rows)]
    structured=structured_generators(n,edges,z,monomials)
    structured_red,structured_pivots=row_reduce(structured,len(monomials))
    assert structured_pivots==pivots and structured_red==red

    # The all-entry coefficient system itself implies the common-square law.
    mi={q:i for i,q in enumerate(monomials)}
    for j in range(1,d):
        square=[0]*len(monomials);square[mi[0,0]]=1;square[mi[j,j]]=-1
        assert membership(square,red,pivots)[0]

    # All nonzero complex diagonal solutions therefore have a common nonzero
    # square and reduce to signs. Exhaust every sign choice modulo overall sign.
    masks=[]
    for row in eqs:
        terms=[]
        for mon,value in row:
            i,j=monomials[mon];mask=0 if i==j else (1<<i)|(1<<j)
            terms.append((mask,value))
        masks.append(terms)
    solutions=[]
    for bits in range(1<<(d-1)):
        assignment=bits<<1
        if all(sum(value*(-1 if (assignment&mask).bit_count()%2 else 1)
                   for mask,value in terms)==0 for terms in masks):
            solutions.append(tuple(-1 if assignment&(1<<i) else 1 for i in range(d)))
    expected={tuple([1]*d)}
    for vertex in range(n):
        signs=[-1 if vertex in edge else 1 for edge in edges]
        expected.add(tuple(q*signs[0] for q in signs))
    assert set(solutions)==expected

    # Nonradicality certificate: every solution obeys the additive four-index
    # linear relation ell, but the coefficient ideal has no degree-one part.
    eindex={e:i for i,e in enumerate(edges)}
    linear={eindex[0,1]:1,eindex[2,3]:1,eindex[0,2]:-1,eindex[1,3]:-1}
    linear_square=[0]*len(monomials)
    for i,a in linear.items():
        for j,b in linear.items():linear_square[mi[tuple(sorted((i,j)))]]+=a*b
    square_in_ideal,multipliers=membership(linear_square,red,pivots)
    cube_certificate=cubic_certificate(linear,red,monomials) if n==4 else None
    linear_times_variables=[]
    for j in range(d):
        product_coeffs=[0]*len(monomials)
        for i,a in linear.items():product_coeffs[mi[tuple(sorted((i,j)))]]+=a
        linear_times_variables.append(membership(product_coeffs,red,pivots)[0])

    # Compare the full quadratic row space with every quadratic vanishing on
    # the rigorously enumerated lines; equality certifies the degree-two part.
    values=S.Matrix([[signs[i]*signs[j] for i,j in monomials] for signs in solutions])
    vanishing_dimension=len(monomials)-values.rank()
    assert red.rows<=vanishing_dimension

    data={'N':n,'wedge_dimension':d,'tensor_square_dimension':d*d,
          'variables':[str(t) for t in z], 'edge_labels':[[a+1,b+1] for a,b in edges],
          'all_x_y_coefficient_nonzero_entry_counts':counts,
          'distinct_normalized_quadratic_rows':len(eqs),'quadratic_ideal_row_rank':red.rows,
          'quadratic_monomials':[[int(a),int(b)] for a,b in monomials],
          'reduced_quadratic_generators':[str(t) for t in equations],
          'reduced_rows':[[[j,str(red[i,j])] for j in range(red.cols) if red[i,j]] for i in range(red.rows)],
          'raw_normalized_rows':[[[j,int(a)] for j,a in row] for row in eqs],
          'raw_row_witnesses':[witness[row] for row in eqs],
          'structured_generator_groups_exactly_equal_full_coefficient_ideal':True,
          'structured_generator_rule':'all common-square relations; on every four-set, ki*k_barj-k_bari*kj, ki*k_bari-kj*k_barj, and tau*(ki-kj), tau=sum of its six entries',
          'common_square_relations_in_coefficient_span':True,
          'all_sign_patterns_checked_modulo_overall_sign':1<<(d-1),
          'solution_sign_lines':[list(q) for q in solutions],
          'solution_line_count':len(solutions),'all_nonzero_solution_ranks':[d],
          'expected_scalar_and_vertex_star_lines_verified':True,
          'radical_linear_witness':str(sum(a*z[i] for i,a in linear.items())),
          'witness_square_in_degree_two_ideal':square_in_ideal,
          'witness_square_reduced_row_coefficients':[str(t) for t in multipliers],
          'witness_cube_original_quadratic_generator_certificate':cube_certificate,
          'witness_times_each_variable_in_degree_two_ideal':linear_times_variables,
          'dimension_of_all_quadrics_vanishing_on_solution_lines':vanishing_dimension,
          'degree_two_ideal_equals_all_vanishing_quadrics':red.rows==vanishing_dimension,
          'elapsed_seconds':round(perf_counter()-start,6)}
    Path(__file__).with_name(f'compute_diagonal_N{n}_results.json').write_text(json.dumps(data,indent=2)+'\n')
    print(f'N={n}: d={d}, raw rows={len(eqs)}, ideal quadratic rank={red.rows}, '
          f'sign lines={len(solutions)}, ell² in ideal={square_in_ideal}, '
          f'I2=all vanishing quadrics:{red.rows==vanishing_dimension}, '
          f'{data["elapsed_seconds"]:.3f}s',flush=True)
    return data


if __name__=='__main__':
    for n in (4,5,6):main_case(n)
    print('ALL DIAGONAL COEFFICIENT IDEALS AND SIGN CLASSIFICATIONS VERIFIED',flush=True)
