#!/usr/bin/env python3
"""Boundary-parameter regularization: fuse epsilon I+zJ before epsilon→0."""
from pathlib import Path
import json
from itertools import product, permutations, combinations_with_replacement
import sympy as S
from verify_boundary_fusion import tensor_perm, embedded, nilpotent, zero

u, eps=S.symbols('u eps')


def symmetric_embedding(n,k):
    words=list(combinations_with_replacement(range(n),k))
    E=S.zeros(n**k,len(words)); F=S.zeros(len(words),n**k)
    for col,w in enumerate(words):
        orbit=sorted(set(permutations(w)))
        for a in orbit:
            idx=0
            for j in a: idx=idx*n+j
            E[idx,col]=1
            F[col,idx]=S.Rational(1,len(orbit))
    return S.SparseMatrix(E),S.SparseMatrix(F)


def row(k):
    n=2; J=nilpotent(n,1); dim=n**k
    z=[u+S.Rational(k+1-2*(i+1),2) for i in range(k)]
    Js=[embedded(n,k,i,J) for i in range(k)]
    B=eps*S.eye(dim)+z[0]*Js[0]
    for j in range(1,k):
        for i in range(j):
            B=B*((z[i]+z[j])*S.eye(dim)+tensor_perm(n,k,i,j))
        B=B*(eps*S.eye(dim)+z[j]*Js[j])
        B=S.SparseMatrix(B.applyfunc(S.expand))
    E,F=symmetric_embedding(n,k)
    K=(F*B*E).applyfunc(S.factor)
    D=F*sum(Js,S.zeros(dim))*E
    col=S.Matrix.hstack(*[S.Matrix(list(D**j)) for j in range(k+1)])
    coeff=list(col.gauss_jordan_solve(S.Matrix(list(K)))[0])
    scalar=S.factor(coeff[0]/eps**k)
    reduced=[S.factor(c/scalar) for c in coeff]
    expected=[eps**(k-j)*S.prod(u-S.Rational(h,2) for h in range(j))/S.factorial(j) for j in range(k+1)]
    print('k',k,'common scalar',scalar,'coefficients of D powers',reduced,flush=True)
    print('falling-u formula?',all(S.factor(a-b)==0 for a,b in zip(reduced,expected)),flush=True)
    return dict(k=k,scalar=str(scalar),coefficients=[str(c) for c in reduced])


if __name__=='__main__':
    out=[row(k) for k in (2,3,4)]
    Path(__file__).with_name('regularized_results.json').write_text(json.dumps(out,indent=2)+'\n')
