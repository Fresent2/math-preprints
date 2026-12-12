#!/usr/bin/env python3
"""Exact nilpotent boundary-fusion checks. Python 3 + SymPy only.

All residual checks retain both independent spectral variables.  Our mixed
reflection equation is the ordinary (untwisted) equation with two different
auxiliary representations; it is not the supplied fundamental--dual equation.
"""
from itertools import combinations, combinations_with_replacement, product
from math import comb
import json
from pathlib import Path
import sympy as S

u, v, x = S.symbols('u v x')


def tensor_perm(n, k, i, j):
    data = {}
    for col, word in enumerate(product(range(n), repeat=k)):
        out = list(word)
        out[i], out[j] = out[j], out[i]
        row = 0
        for z in out:
            row = row*n+z
        data[row, col] = 1
    return S.SparseMatrix(n**k, n**k, data)


def embedded(n, k, i, M):
    factors = [S.eye(n)]*k
    factors[i] = M
    return S.SparseMatrix(S.kronecker_product(*factors))


def nilpotent(n, r):
    assert 2*r <= n
    J = S.zeros(n)
    for i in range(r):
        J[i, r+i] = 1
    return S.SparseMatrix(J)


def zero(M):
    return all(S.expand(q) == 0 for q in M.todok().values())


def power_data(n, k, sigma):
    words = list((combinations_with_replacement if sigma == 1 else combinations)(range(n), k))
    index = {w: i for i, w in enumerate(words)}
    d = len(words)
    generators = {}
    for i in range(n):
        for j in range(n):
            G = S.zeros(d)
            for col, w in enumerate(words):
                if sigma == 1:
                    if j not in w:
                        continue
                    out = list(w)
                    out.remove(j)
                    out.append(i)
                    out.sort()
                    G[index[tuple(out)], col] += w.count(j)
                else:
                    if j not in w or (i != j and i in w):
                        continue
                    out = list(w)
                    p = out.index(j)
                    out[p] = i
                    inv = sum(out[a] > out[b] for a in range(k) for b in range(a+1,k))
                    out.sort()
                    G[index[tuple(out)], col] += (-1)**inv
            generators[i,j] = S.SparseMatrix(G)
    omega = S.zeros(n*d)
    for i in range(n):
        for j in range(n):
            E = S.zeros(n)
            E[i,j] = 1
            omega += S.kronecker_product(E, generators[j,i])
    return words, index, S.SparseMatrix(omega)


def induced_J(n, k, sigma, r, words, index):
    K = S.zeros(len(words))
    for col, w in enumerate(words):
        if all(r <= j < 2*r for j in w):
            K[index[tuple(j-r for j in w)], col] = 1
    return S.SparseMatrix(K)


def check_mixed(n, k, sigma, r):
    words, index, omega = power_data(n,k,sigma)
    d = len(words)
    J = nilpotent(n,r)
    K = induced_J(n,k,sigma,r,words,index)
    A = S.SparseMatrix(S.kronecker_product(J,S.eye(d)))
    B = S.SparseMatrix(S.kronecker_product(S.eye(n),K))
    H = omega-S.Rational(sigma*(k-1),2)*S.eye(n*d)
    def R(t):
        return S.SparseMatrix(t*S.eye(n*d)+H)
    assert zero(A*omega*B) and zero(B*omega*A)
    assert zero(H*A*B-A*B*H)
    residual = R(u-v)*A*R(u+v)*B-B*R(u+v)*A*R(u-v)
    assert zero(residual)
    expected = comb(r+k-1,k) if sigma == 1 else (comb(r,k) if r >= k else 0)
    assert K.rank() == expected and zero(K*K)
    return dict(n=n,k=k,kind='symmetric' if sigma==1 else 'exterior',
                dimension=d,rank_J=r,rank_K=expected,all_u_v_residual_zero=True,
                square_zero=True,matrix_entries=[(i,j,str(a)) for (i,j),a in K.todok().items()])


def pair_embedding(n, sigma):
    words=list(combinations_with_replacement(range(n),2) if sigma==1 else combinations(range(n),2))
    E=S.zeros(n*n,len(words))
    F=S.zeros(len(words),n*n)
    for c,(i,j) in enumerate(words):
        if i == j:
            E[i*n+j,c]=1
            F[c,i*n+j]=1
        else:
            E[i*n+j,c]=1
            E[j*n+i,c]=sigma
            F[c,i*n+j]=S.Rational(1,2)
            F[c,j*n+i]=S.Rational(sigma,2)
    assert F*E == S.eye(len(words))
    return S.SparseMatrix(E),S.SparseMatrix(F)


def check_typed_np(n,sigma,r):
    """The exact equation (3.3) of arXiv:1509.02426v2, specialized."""
    E,F=pair_embedding(n,sigma)
    E3=S.SparseMatrix(S.kronecker_product(E,S.eye(n)))
    F3=S.SparseMatrix(S.kronecker_product(F,S.eye(n)))
    I=S.eye(n**3)
    P13=tensor_perm(n,3,0,2)
    P23=tensor_perm(n,3,1,2)
    z1=u+S.Rational(sigma,2)
    z2=u-S.Rational(sigma,2)
    def R_a(t1,t2,t3):
        return S.SparseMatrix(F3*((t1-t3)*I+P13)*((t2-t3)*I+P23)*E3)
    def R_b(t3,t1,t2):
        return S.SparseMatrix(F3*((t3-t2)*I+P23)*((t3-t1)*I+P13)*E3)
    J=nilpotent(n,r)
    P12=tensor_perm(n,2,0,1)
    Kraw=F*S.kronecker_product(J,S.eye(n))*(2*u*S.eye(n*n)+P12)*S.kronecker_product(S.eye(n),J)*P12*E
    Kinduced=F*S.kronecker_product(J,J)*E
    assert zero(S.SparseMatrix(Kraw-2*sigma*u*Kinduced))
    Kblock=S.SparseMatrix(S.kronecker_product(Kinduced,S.eye(n)))
    K3=S.SparseMatrix(S.kronecker_product(S.eye(E.cols),J))
    residual=R_a(z1,z2,v)*Kblock*R_b(v,-z2,-z1)*K3-K3*R_a(z1,z2,-v)*Kblock*R_b(-v,-z2,-z1)
    assert zero(residual)
    print(f'NP typed fused RE N={n}, sigma={sigma}, r={r}: all u,v exact zero; raw K=2*sigma*u*induced J')


def check_recursive_word(n,k,r):
    """Unprojected boundary word, independent spectral parameters."""
    zz=S.symbols('z1:'+str(k+1))
    J=nilpotent(n,r)
    dim=n**k
    current=embedded(n,k,0,J)
    scalar=S.Integer(1)
    for j in range(1,k):
        for i in range(j):
            current=current*((zz[i]+zz[j])*S.eye(dim)+tensor_perm(n,k,i,j))
            scalar*=zz[i]+zz[j]
        current=current*embedded(n,k,j,J)
        current=S.SparseMatrix(current.applyfunc(S.expand))
    target=scalar*S.kronecker_product(*([J]*k))
    assert zero(S.SparseMatrix(current-target))
    print(f'Recursive boundary word N={n}, k={k}, r={r}: exactly prod(i<j)(zi+zj)*J^tensor{k}')


def main():
    out=[]
    for params in [(3,2,1,1),(3,2,-1,1),(4,2,1,2),(4,2,-1,2),
                   (4,3,1,2),(4,3,-1,2),(4,4,1,2),(6,3,-1,3)]:
        row=check_mixed(*params)
        out.append(row)
        print({k:v for k,v in row.items() if k!='matrix_entries'})
    for params in [(3,1,1),(4,1,2),(4,-1,2)]:
        check_typed_np(*params)
    for params in [(3,3,1),(4,3,2),(4,4,2)]:
        check_recursive_word(*params)
    dest=Path(__file__).with_name('boundary_results.json')
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print('ALL BOUNDARY CHECKS PASSED')


if __name__ == '__main__':
    main()
