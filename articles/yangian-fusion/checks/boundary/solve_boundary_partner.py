#!/usr/bin/env python3
"""Classify unknown meromorphic partners of a fixed square-zero fundamental J.

For G(x)=(x+c)I+Omega, equate the independent fundamental parameter u.
First solve [J_1 Omega+Omega J_1, I tensor T]=0, then the remaining pencil
[Omega J_1 Omega,I tensor T]-2v(J_1 Omega (I tensor T)-(I tensor T)Omega J_1)=0.
No ansatz on entries of T(v) is imposed.
"""
from pathlib import Path
import json
import sympy as S
from verify_boundary_fusion import power_data, nilpotent, induced_J, zero

v=S.symbols('v')


def commutator_matrix(K):
    d=K.rows
    M=S.zeros(d*d,d*d)
    for i in range(d):
        for j in range(d):
            row=i*d+j
            for a in range(d):
                M[row,a*d+j]+=K[i,a]
                M[row,i*d+a]-=K[a,j]
    return S.SparseMatrix(M)


def solve(n,k,sigma,r):
    words,index,O=power_data(n,k,sigma)
    d=len(words)
    A=S.SparseMatrix(S.kronecker_product(nilpotent(n,r),S.eye(d)))
    anti=A*O+O*A
    blocks=[]
    for i in range(n):
        for j in range(n):
            K=anti[i*d:(i+1)*d,j*d:(j+1)*d]
            if K != S.zeros(d):
                blocks.append(commutator_matrix(K))
    M=S.Matrix.vstack(*blocks)
    basis=M.nullspace()
    print(f'N={n}, k={k}, sigma={sigma}, r={r}: centralizer dimension {len(basis)}',flush=True)
    Ts=[S.SparseMatrix(d,d,list(t)) for t in basis]
    D=O*A*O
    cols=[]
    for T in Ts:
        B=S.SparseMatrix(S.kronecker_product(S.eye(n),T))
        H=D*B-B*D-2*v*(A*O*B-B*O*A)
        cols.append(S.Matrix(list(H)))
    pencil=S.Matrix.hstack(*cols)
    null=pencil.nullspace()
    solutions=[]
    for q in null:
        T=S.zeros(d)
        for c,U in zip(q,Ts):
            T+=c*U
        T=T.applyfunc(S.factor)
        solutions.append(T)
        print('  partner rank',T.rank(),'nonzero entries',[(i,j,str(a)) for (i,j),a in T.todok().items()],flush=True)
    print('  generic rational nullity',len(null),flush=True)
    induced=induced_J(n,k,sigma,r,words,index)
    is_span_induced=False
    if len(solutions)==1 and induced.rank()>0:
        first=next(iter(induced.todok()))
        q=solutions[0][first]/induced[first]
        is_span_induced=zero(S.SparseMatrix(solutions[0]-q*induced))
    # A selected maximal minor provides a finite exact exceptional set.  Record
    # pivots and its determinant; parameter roots can then be examined exactly.
    generic_rank=len(Ts)-len(null)
    _,pivotcols=pencil.rref()
    reduced=pencil[:,list(pivotcols)]
    _,pivotrows=reduced.T.rref()
    sq=reduced[list(pivotrows),:]
    minor=S.factor(sq.det()) if generic_rank else S.Integer(1)
    exceptional=[]
    for root in S.solve(minor,v):
        exceptional.append({'v':str(root),'nullity':len(Ts)-pencil.subs(v,root).rank()})
    row=dict(n=n,k=k,sigma=sigma,r=r,dimension=d,centralizer_dimension=len(basis),
             generic_nullity=len(null),span_induced=is_span_induced,
             maximal_minor=str(minor),minor_rows=list(pivotrows),minor_columns=list(pivotcols),
             exceptional=exceptional,
             solution_entries=[[(i,j,str(a)) for (i,j),a in T.todok().items()] for T in solutions])
    Path(__file__).with_name(f'partner_N{n}_k{k}_sig{sigma}_r{r}.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,nargs=4,action='append',
                        metavar=('N','K','SIGMA','RANK_J'),
                        help='Repeat to solve selected cases; default runs the six primary examples.')
    args=parser.parse_args()
    rows=[]
    cases=args.case or [(3,2,1,1),(3,2,-1,1),(4,2,1,2),(4,2,-1,2),(3,3,1,1),(4,3,1,2)]
    for pars in cases:
        rows.append(solve(*pars))
    Path(__file__).with_name('partner_results.json').write_text(json.dumps(rows,indent=2)+'\n')
