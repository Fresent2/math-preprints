#!/usr/bin/env python3
"""Exhaustive exact reflection-equation checks, independent of pairwise criterion.

All coefficients are Laurent polynomials in (q,u,v) with integer coefficients.
Each full N^2 by N^2 residual is evaluated on every tensor basis vector by the
four operators in their actual order. No scalar reflection identities are used
to decide whether a residual vanishes. The target range is N=2,...,8.

We enumerate every directed matching (disjoint sources and targets), not only
the admissible ones. Exponents are the unique candidates fixed relative to the
last source. Nonadmissible matchings are expected to have a nonzero residual.
General completeness still rests on the mathematical proof, not enumeration.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import platform
import time

Poly = dict[tuple[int, int, int], int]
ONE: Poly = {(0, 0, 0): 1}


def add(a: Poly, b: Poly, scale: int = 1) -> Poly:
    c = a.copy()
    for e, x in b.items():
        y = c.get(e, 0) + scale * x
        if y:
            c[e] = y
        elif e in c:
            del c[e]
    return c


def mul(a: Poly, b: Poly) -> Poly:
    c: Poly = {}
    for e, x in a.items():
        for f, y in b.items():
            g = tuple(e[k] + f[k] for k in range(3))
            c[g] = c.get(g, 0) + x*y
    return {e: x for e, x in c.items() if x}


def mon(q=0, u=0, v=0, c=1) -> Poly:
    return {(q, u, v): c} if c else {}


def push(out, ij, p):
    if p:
        out[ij] = add(out.get(ij, {}), p)
        if not out[ij]:
            del out[ij]


def r_action(state, uvsign):
    """Denominator-cleared R(u/v) or R(uv), uvsign=-1 or +1."""
    out = {}
    swap = add(ONE, mon(u=1, v=uvsign), -1)
    diag = add(mon(q=1), mon(q=-1, u=1, v=uvsign), -1)
    omega = add(mon(q=1), mon(q=-1), -1)
    for (i, j), p in state.items():
        if i == j:
            push(out, (i, j), mul(p, diag))
        else:
            push(out, (j, i), mul(p, swap))
            bij = mul(omega, mon(u=1, v=uvsign)) if i < j else omega
            push(out, (i, j), mul(p, bij))
    return out


def k_action(state, entries, var):
    out = {}
    for (i, j), p in state.items():
        for target, exponent, coeff in entries.get(j, ()):
            weight = mon(u=exponent if var == 'u' else 0,
                         v=exponent if var == 'v' else 0, c=coeff)
            push(out, (i, target), mul(p, weight))
    return out


def residual_column(n, entries, i, j):
    basis = {(i, j): ONE}
    # LHS = R(u/v) K2(u) R(uv) K2(v)
    lhs = r_action(k_action(r_action(k_action(basis, entries, 'v'), 1), entries, 'u'), -1)
    # RHS = K2(v) R(uv) K2(u) R(u/v)
    rhs = k_action(r_action(k_action(r_action(basis, -1), entries, 'u'), 1), entries, 'v')
    residual = dict(lhs)
    for ij, p in rhs.items():
        push(residual, ij, {e: -x for e, x in p.items()})
    return residual


def full_residual(n, entries):
    result = {}
    for i, j in it.product(range(n), repeat=2):
        for (k, l), p in residual_column(n, entries, i, j).items():
            result[(k, l, i, j)] = p
    return result


def matching_entries(source, target, exponents, coeff=None):
    coeff = coeff or [1]*len(source)
    return {j: [(i, m, c)] for j, i, m, c in zip(source, target, exponents, coeff)}


def canonical_poly(poly):
    return [[*e, c] for e, c in sorted(poly.items())]


def sympy_validation():
    """Compare the Laurent engine with independent ordinary matrix products."""
    import sympy as s
    q, u, v = s.symbols('q u v', nonzero=True)
    def expression(p):
        return sum(c*q**a*u**b*v**d for (a,b,d),c in p.items())
    def matrix_r(n,z):
        M = s.zeros(n*n)
        for i,j in it.product(range(n), repeat=2):
            if i==j:
                M[i*n+j,i*n+j] = q-z/q
            else:
                M[j*n+i,i*n+j] = 1-z
                M[i*n+j,i*n+j] = (q-1/q)*(z if i<j else 1)
        return M
    examples = [
        (3, {0:[(1,0,2),(2,1,-1)], 1:[(2,-1,3)], 2:[(2,2,1)]}),
        (4, matching_entries([0,3],[2,1],[0,0])),
        (4, matching_entries([0,1],[2,3],[0,0])),
    ]
    compared = 0
    for n, entries in examples:
        Ku, Kv = s.zeros(n),s.zeros(n)
        for j, terms in entries.items():
            for i,m,c in terms:
                Ku[i,j] += c*u**m
                Kv[i,j] += c*v**m
        A,B=matrix_r(n,u/v),matrix_r(n,u*v)
        X,Y=s.kronecker_product(s.eye(n),Ku),s.kronecker_product(s.eye(n),Kv)
        M=A*X*B*Y-Y*B*X*A
        exact=full_residual(n,entries)
        for k,l,i,j in it.product(range(n),repeat=4):
            assert s.expand(M[k*n+l,i*n+j]-expression(exact.get((k,l,i,j),{})))==0
            compared+=1
    return compared


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-n',type=int,default=8)
    parser.add_argument('--output',type=Path,default=Path('full_residual_results.json'))
    args=parser.parse_args()
    start=time.perf_counter()
    checks=sympy_validation()
    print(f'Laurent engine / independent SymPy full-matrix entries compared: {checks}',flush=True)
    rows=[]; digest=hashlib.sha256()
    for n in range(2,args.max_n+1):
        for rank in range(1,n//2+1):
            good=bad=columns=0
            for source in it.combinations(range(n),rank):
                complement=tuple(j for j in range(n) if j not in source)
                for targetset in it.combinations(complement,rank):
                    for target in it.permutations(targetset):
                        exponent=tuple(int(t<target[-1]) for t in target)
                        predicted=all(exponent[p]-exponent[s]==int(target[p]<target[s])
                                      for p in range(rank) for s in range(p+1,rank))
                        # Different integer edge coefficients make coefficient cancellation nontrivial.
                        entries=matching_entries(source,target,exponent,list(range(2,rank+2)))
                        residual=full_residual(n,entries)
                        actual=not residual
                        assert actual==predicted,(n,source,target,exponent,residual)
                        columns+=n*n
                        if actual:
                            good+=1
                        else:
                            bad+=1
                        digest.update(repr((n,source,target,exponent,actual)).encode())
            expected=rank*math.comb(n,rank)*math.comb(n-rank,rank)
            assert good==expected
            row=dict(n=n,rank=rank,admissible=good,rejected=bad,
                     all_directed_matchings=good+bad,full_columns=columns)
            rows.append(row)
            print(json.dumps(row),flush=True)
    controls=[
        ('missing spectral exponent',4,matching_entries([0,1],[2,3],[0,0])),
        ('overlapping source and target / chain',3,matching_entries([0,1],[1,2],[0,0])),
        ('directed three-cycle',3,matching_entries([0,1,2],[1,2,0],[0,0,0])),
        ('two entries in one row',3,{0:[(2,0,1)],1:[(2,0,1)]}),
        ('diagonal projection',3,{0:[(0,0,1)]}),
    ]
    negative=[]
    for name,n,entries in controls:
        residual=full_residual(n,entries)
        assert residual,name
        position=sorted(residual)[0]
        witness=dict(name=name,n=n,nonzero_entries=len(residual),
                     output_input_zero_based=position,laurent_polynomial=canonical_poly(residual[position]))
        negative.append(witness)
        print('Negative control: '+json.dumps(witness),flush=True)
    out=dict(python=platform.python_version(),symbolic_variables=['q','u','v'],
             method='Full tensor-basis action, exact Laurent polynomials over Z',
             sympy_engine_comparison_entries=checks,enumeration=rows,negative_controls=negative,
             enumeration_sha256=digest.hexdigest(),elapsed_seconds=time.perf_counter()-start)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(f'All checks passed in {out["elapsed_seconds"]:.3f} seconds.',flush=True)


if __name__=='__main__':
    main()
