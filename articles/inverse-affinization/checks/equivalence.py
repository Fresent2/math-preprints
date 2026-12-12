"""Complete finite RV equivalence test for classified rational matrices.

For exact input matrices with matching support, the complete bulk symmetry
theorem reduces all words to at most 4N discrete choices. Scalar and constant
diagonal factors are then determined by rational entry ratios. This is not a
solver for unknown parameter specializations of two symbolic families.
"""
import sympy as s
from reflection_braided import gauge,is_zero

def nonzero(x):return s.cancel(x)!=0
def constant(x,u):return u not in s.cancel(x).free_symbols

def diagonal_match(M,L,u):
    n=M.rows
    if any(nonzero(M[i,j])!=nonzero(L[i,j]) for i in range(n) for j in range(n)):
        return None
    diagonal=[i for i in range(n) if nonzero(M[i,i])]
    edges=[(i,j) for i in range(n) for j in range(n) if i!=j and nonzero(M[i,j])]
    if not diagonal and not edges:
        return s.Integer(1),s.eye(n)
    ratios={(i,j):s.cancel(L[i,j]/M[i,j]) for i,j in edges}
    if diagonal:
        i=diagonal[0];g=s.cancel(L[i,i]/M[i,i])
        if any(s.cancel(L[j,j]-g*M[j,j])!=0 for j in diagonal):return None
    else:
        g0=ratios[edges[0]]
        rel={ij:s.cancel(r/g0) for ij,r in ratios.items()}
        if any(not constant(r,u) for r in rel.values()):return None
        products=[s.cancel(rel[i,j]*rel[j,i]) for i,j in edges if i<j and (j,i) in rel]
        if products:
            c2=products[0]
            if any(s.cancel(x-c2)!=0 for x in products):return None
            g=s.sqrt(c2)*g0
        else:
            g=g0
    rel={ij:s.cancel(r/g) for ij,r in ratios.items()}
    if any(not constant(r,u) for r in rel.values()):return None
    d=[s.Integer(1)]*n;seen=set()
    for i,j in edges:
        pair=frozenset((i,j))
        if pair in seen:continue
        seen.add(pair)
        if (j,i) in rel:
            if s.simplify(rel[i,j]*rel[j,i]-1)!=0:return None
        d[i]=1;d[j]=rel[i,j]
    D=s.diag(*d)
    if not is_zero(L-g*D.inv()*M*D):return None
    return s.cancel(g),D

def equivalent(K,L,u):
    K=s.Matrix(K);L=s.Matrix(L)
    if K.shape!=L.shape:return None
    n=K.rows
    for sign in (1,-1):
        base=K.subs(u,sign*u)
        for transpose in (False,True):
            source=base.T if transpose else base
            for k in range(n):
                M=gauge(source,u,k)
                result=diagonal_match(M,L,u)
                if result is not None:
                    g,D=result
                    return {'spectral_sign':sign,'transpose':transpose,
                            'cyclic_power':k,'scalar':g,'diagonal':D}
    return None

def demo():
    from pathlib import Path
    import json
    u=s.Symbol('u');n=4
    Q=s.zeros(n);Q[0,1]=1
    R=s.zeros(n);R[1,2]=1
    U=s.eye(n)+(u-1/u)*Q
    V=s.eye(n)+(u-1/u)*R
    assert equivalent(U,U.T,u) is not None
    assert equivalent(U,V,u) is None
    A=s.diag(0,0,1,1);A[2,0]=A[1,3]=1
    K=s.eye(4)+(u-1/u)/(2-u)*A
    transformed=gauge(K,u,2)/(u*u*(2-1/u)/(2-u))
    assert equivalent(K,transformed,u) is not None
    assert equivalent(K,s.eye(4)+(u-1/u)/(3-u)*A,u) is None
    # Full two-way generalized involution: every diagonal is zero.
    J=s.zeros(4)
    for i in range(4):J[i,3-i]=1
    D=s.diag(2,3,5,7)
    assert equivalent(J,(u+1)/(u-2)*D.inv()*J*D,u) is not None
    # Symmetric nonzero-diagonal normal form and arbitrary allowed word.
    beta=s.Rational(3,2);gamma=s.Rational(8,3)
    left=(beta*u*u+gamma*u)/(u*u-1)
    right=(beta+gamma*u)/(u*u-1)
    T=s.Matrix([[left,0,0,1],[0,left,1,0],[0,1,right,0],[1,0,0,right]])
    target=(u*u+2)/(u+3)*D.inv()*gauge(T.subs(u,-u),u,1)*D
    assert equivalent(T,target,u) is not None
    out={'checks':6,'all_passed':True,
         'oneway_unipotent_rotation_negative_control':True,
         'zero_diagonal_two_way_case':True,
         'arbitrary_two_way_gauge_word':True,
         'max_discrete_candidates':'4N',
         'scope':'Exact instantiated rational matrices; not solving for unknown symbolic parameter specializations.'}
    Path('equivalence_verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':demo()
