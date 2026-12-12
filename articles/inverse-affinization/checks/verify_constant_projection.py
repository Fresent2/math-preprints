#!/usr/bin/env python3
"""Exact convention and finite local certificates for constant idempotents.

This is a check of the written all-dimensional proof, not a substitute for it.
Requires SymPy. Run from any directory; no filesystem writes occur by default.
"""
from itertools import combinations, product
import json
import sympy as s

q = s.symbols("q", nonzero=True)
w = q - 1/q


def braid(n):
    T = s.zeros(n*n)
    for i, j in product(range(n), repeat=2):
        T[j*n+i, i*n+j] += 1
        T[i*n+j, i*n+j] += w*int(i > j) + (q-1)*int(i == j)
    return T


def residual(A):
    n = A.rows
    T = braid(n)
    M = s.kronecker_product(s.eye(n), A)
    return (T*M*T*M - M*T*M*T).applyfunc(s.factor)


def zeros(M):
    return all(s.cancel(x) == 0 for x in M)


def check_coefficient_formula():
    n = 3
    A = s.Matrix(n, n, s.symbols("a:9"))
    C = residual(A)
    t = lambda i, j: w*int(i > j)+(q-1)*int(i == j)
    F = [A*s.diag(*(t(i,j) for j in range(n)))*A for i in range(n)]
    for k,l,i,j in product(range(n), repeat=4):
        z = ((t(k,l)-t(i,j))*A[k,j]*A[l,i]
             +int(l == i)*F[i][k,j]-int(k == j)*F[j][l,i]
             +int(k == i)*(t(i,l)-t(i,j))*F[i][l,j])
        assert s.cancel(C[k*n+l,i*n+j]-z) == 0
    return n**4


def check_local_cases():
    cases = 0
    # Every one-edge linear cross term uses at most three distinct indices.
    # These order-preserving representatives cover endpoint and third-index cases.
    c = s.symbols("c", nonzero=True)
    for n in (2,3):
        for a,b in product(range(n), repeat=2):
            if a == b:
                continue
            for cut in range(n+1):
                if not min(a,b) < cut <= max(a,b):
                    continue
                A = s.diag(*(int(i >= cut) for i in range(n)))
                A[a,b] = c
                assert zeros(A*A-A)
                assert zeros(residual(A))
                cases += 1
    return cases


def check_two_edge_cases():
    c,d = s.symbols("c d", nonzero=True)
    n = 4
    cases = 0
    for source in combinations(range(n),2):
        target = sorted(set(range(n))-set(source), reverse=True)
        lo = max(min(i,j) for i,j in zip(source,target))
        hi = min(max(i,j) for i,j in zip(source,target))
        assert lo < hi
        for cut in range(lo+1, hi+1):
            A = s.diag(*(int(i >= cut) for i in range(n)))
            for src,dst,coeff in zip(source,target,(c,d)):
                A[dst,src] = coeff
            assert zeros(A*A-A)
            assert zeros(residual(A))
            cases += 1
    return cases


def check_negative_control():
    # It is an idempotent with a crossing cut but an increasing directed map.
    A = s.diag(0,0,1,1)
    A[2,0] = A[3,1] = 1
    assert A*A == A
    C = residual(A)
    bad = [(i,j,str(x)) for i,row in enumerate(C.tolist())
           for j,x in enumerate(row) if x != 0]
    assert bad
    return {"nonzero_components":len(bad), "first":bad[0]}


if __name__ == "__main__":
    print(json.dumps({
        "sympy":s.__version__,
        "generic_coefficient_formula_checks":check_coefficient_formula(),
        "one_edge_local_cases":check_local_cases(),
        "two_edge_cases":check_two_edge_cases(),
        "negative_control":check_negative_control(),
    }, indent=2))
