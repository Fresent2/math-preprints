#!/usr/bin/env python3
"""Limited, exact constant-reflection search on Lambda^2 C^5.

Exhausts rank-two matrices with exactly two nonzero coordinate entries, up to
vertex permutations, including arbitrary nonzero complex coefficient ratios.
Separately samples signed partial matchings of rank4/5. A failed sample is
never interpreted as a classification of arbitrary 10x10 matrices.
"""
from itertools import combinations,permutations
from pathlib import Path
from time import perf_counter
import json,random
import numpy as np
import sympy as S
from compute_diagonal_coefficients import bulk_coefficients


def conditions(K,C):
    d=K.shape[0];assert np.max(np.abs(K))<=2
    assert not np.any(K@K)
    A=np.kron(K,np.eye(d,dtype=np.int64));B=np.kron(np.eye(d,dtype=np.int64),K)
    AC=A@C;BC=B@C;CA=C@A;CB=C@B
    AB=np.kron(K,K)
    return (AC@B-BC@A,C@AB-AB@C,CA@CB-BC@AC)


def first_failure(values):
    for name,M in zip(['B','D','E'],values):
        nz=np.argwhere(M!=0)
        if len(nz):
            i,j=map(int,nz[0]);return [name,i,j,int(M[i,j])]
    return None


def main():
    start=perf_counter();edges,R,Cdict=bulk_coefficients(5);d=len(edges);dim=d*d
    C=np.zeros((dim,dim),dtype=np.int64)
    for (i,j),value in Cdict.items():C[i,j]=value
    index={edge:i for i,edge in enumerate(edges)}
    # Every matrix product has at most four bounded-entry factors in dimension
    # 100. With |Kij|<=2, the loose bound 8*100^3=8,000,000 is below 2^63.
    integer_bound=8*dim**3;assert integer_bound<2**63
    edge_maps=[]
    for perm in permutations(range(5)):
        edge_maps.append([index[tuple(sorted((perm[a],perm[b])))] for a,b in edges])
    def canonical(support):
        return min(tuple(sorted((mapping[i],mapping[j]) for i,j in support)) for mapping in edge_maps)
    representatives=set();support_count=0
    for sources in combinations(range(d),2):
        remaining=[i for i in range(d) if i not in sources]
        for targets in combinations(remaining,2):
            for image in permutations(targets):
                support=tuple(zip(image,sources));support_count+=1
                representatives.add(canonical(support))
    t=S.symbols('t');rank2=[];successful=[]
    for support in sorted(representatives):
        X=np.zeros((d,d),dtype=np.int64);Y=X.copy()
        X[support[0]]=1;Y[support[1]]=1
        c0=conditions(X,C);plus=conditions(X+Y,C);minus=conditions(X-Y,C)
        triples=set()
        for A,B,D in zip(c0,plus,minus):
            assert np.all((B-D)%2==0) and np.all((B+D)%2==0)
            linear=(B-D)//2;quadratic=(B+D)//2-A
            for a,b,c in zip(A.flat,linear.flat,quadratic.flat):
                triple=(int(a),int(b),int(c))
                if triple!=(0,0,0):triples.add(triple)
        common=S.Poly(0,t)
        for a,b,c in sorted(triples):
            common=S.gcd(common,S.Poly(a+b*t+c*t*t,t))
            if common.degree()==0:break
        if common.is_zero:
            roots=['arbitrary nonzero complex t']
        else:
            roots=[str(q) for q in S.solve(common.as_expr(),t) if q!=0]
        item={'support':[[int(i),int(j)] for i,j in support],
              'gcd_of_all_exact_B_D_E_entry_polynomials':str(common.monic().as_expr()) if not common.is_zero else '0',
              'nonzero_complex_solution_ratios':roots}
        rank2.append(item)
        if roots:successful.append(item)
    print('EXHAUSTIVE two-entry rank2 supports',support_count,'S5 orbits',len(representatives),
          'successful orbits',len(successful),flush=True)
    assert support_count==2520 and len(representatives)==26
    assert not successful, 'The claimed complete two-entry rank2 exclusion changed.'

    # Natural controls: exact exterior infinitesimal rank-one J, a rank-one
    # exterior power of rank-two J, and SO6 nilpotents extended by zero.
    controls=[]
    def record(name,K):
        failure=first_failure(conditions(K,C))
        item={'name':name,'rank':int(S.Matrix(K.tolist()).rank()),'satisfies_full_constant_reflection':failure is None,
              'first_nonzero_coefficient_condition':failure,
              'entries':[[int(i),int(j),int(K[i,j])] for i,j in np.argwhere(K!=0)]}
        controls.append(item);return item
    def unit(i,j):
        M=np.zeros((d,d),dtype=np.int64);M[i,j]=1;return M
    e4=[index[e] for e in combinations(range(4),2)]
    for r in (1,2,3):
        M=np.zeros((d,d),dtype=np.int64)
        for i,sign in zip(range(r),(1,-1,1)):M[e4[i],e4[5-i]]=sign
        result=record('SO6_selfadjoint_square_zero_rank'+str(r)+'_extended_by_zero',M)
        assert result['rank']==r and result['satisfies_full_constant_reflection']==(r==1)
    M=unit(e4[0],e4[4])+unit(e4[1],e4[5])
    result=record('SO6_skew_square_zero_rank2_extended_by_zero',M)
    assert result['rank']==2 and not result['satisfies_full_constant_reflection']
    J=np.zeros((d,d),dtype=np.int64)
    for col,(a,b) in enumerate(edges):
        word=[a,b]
        if 3 not in word:continue
        word[word.index(3)]=0
        if word[0]==word[1]:continue
        sign=1 if word[0]<word[1] else -1
        J[index[tuple(sorted(word))],col]=sign
    result=record('rho(E14)_rank3',J)
    assert result['rank']==3 and result['satisfies_full_constant_reflection']
    result=record('Lambda2_rank2_J_rank1',unit(index[0,1],index[2,3]))
    assert result['rank']==1 and result['satisfies_full_constant_reflection']

    seed=20261206;rng=random.Random(seed);samples=[];found=[]
    for rank in (4,5):
        for number in range(512):
            order=list(range(d));rng.shuffle(order)
            targets=order[:rank];sources=order[rank:2*rank]
            K=np.zeros((d,d),dtype=np.int64)
            for i,j in zip(targets,sources):K[i,j]=rng.choice((-1,1))
            failure=first_failure(conditions(K,C))
            item={'rank':rank,'sample_index':number,
                  'entries':[[int(i),int(j),int(K[i,j])] for i,j in np.argwhere(K!=0)],
                  'first_nonzero_coefficient_condition':failure}
            samples.append(item)
            if failure is None:found.append(item)
        print('FINITE signed partial-matching sample rank',rank,'count512, solutions',
              sum(q['rank']==rank for q in found),flush=True)
    assert len(samples)==1024
    # This asserts only the reproducible expected output of this fixed sample.
    # It is not an assertion that arbitrary rank4/5 solutions do not exist.
    assert not found, 'The frozen finite-sample output changed; inspect any newly found example.'
    result={'N':5,'wedge_dimension':d,'basis_edges':[[a+1,b+1] for a,b in edges],
            'arithmetic':'bounded exact int64; every multiplication bound at most 8,000,000',
            'safe_integer_bound':integer_bound,
            'rank2_two_entry_supports_exhausted':support_count,
            'rank2_support_orbits_under_S5':len(representatives),
            'rank2_arbitrary_complex_ratio_checks':rank2,'rank2_successes':successful,
            'natural_controls':controls,'random_seed':seed,
            'finite_signed_partial_matching_samples':samples,'sample_solutions':found,
            'expected_exact_subclass_and_fixed_sample_outputs_asserted':True,
            'scope':'No conclusion about general rank2/4/5 constant solutions; only the stated two-entry rank2 subclass is exhaustive.',
            'runtime_seconds':round(perf_counter()-start,6)}
    Path(__file__).with_name('numeric_exterior5_search_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('LIMITED EXACT N5 SEARCH FINISHED; NO GENERAL NONEXISTENCE CLAIM',flush=True)


if __name__=='__main__':main()
