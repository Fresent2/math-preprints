#!/usr/bin/env python3
"""Exact rational Pieri fusion checks, R(s)=s I+P.

Convention: L_a(z)=I+P/(z-a); coproduct order L_1 L_2.
s=b-a; unbraided intertwiner F L_source=L_target F, target order reversed.
No floating point arithmetic is used.
"""
from __future__ import annotations
import argparse, itertools, json, math, time
from pathlib import Path
import sympy as sp


def assert_zero(M, label):
    bad = [(i,j,sp.factor(v)) for (i,j),v in M.todok().items() if sp.expand(v)!=0]
    if bad:
        raise AssertionError((label,bad[:3]))
    print('PASS',label,flush=True)


def perm_matrix(N,k,i,j):
    """Swap tensor slots i,j in V^tensor k."""
    basis=list(itertools.product(range(N),repeat=k))
    index={x:r for r,x in enumerate(basis)}
    entries={}
    for c,x in enumerate(basis):
        y=list(x);y[i],y[j]=y[j],y[i]
        entries[index[tuple(y)],c]=sp.S.One
    return sp.SparseMatrix(N**k,N**k,entries)


def sign_of_permutation(p):
    return -1 if sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))%2 else 1


def embedding(N,k,sigma):
    """Integer embedding of Sym^k (sigma=+1) or wedge^k (sigma=-1)."""
    words=list(itertools.product(range(N),repeat=k))
    idx={w:i for i,w in enumerate(words)}
    labels=list(itertools.combinations_with_replacement(range(N),k) if sigma==1
                else itertools.combinations(range(N),k))
    entries={}
    for col,label in enumerate(labels):
        if sigma==1:
            for w in set(itertools.permutations(label)):
                entries[idx[w],col]=sp.S.One
        else:
            for p in itertools.permutations(range(k)):
                entries[idx[tuple(label[i] for i in p)],col]=sp.Integer(sign_of_permutation(p))
    J=sp.SparseMatrix(N**k,len(labels),entries)
    gram=J.T*J
    left=sp.diag(*[1/gram[i,i] for i in range(gram.rows)])*J.T
    return J,sp.SparseMatrix(left),labels


def E(N,i,j):
    return sp.SparseMatrix(N,N,{(i,j):sp.S.One})


def generators(N,k,sigma):
    J,D,labels=embedding(N,k,sigma)
    I=sp.eye(N)
    reps={}
    for i in range(N):
      for j in range(N):
        total=sp.zeros(N**k,N**k)
        for q in range(k):
          factors=[I]*k;factors[q]=E(N,i,j)
          total+=sp.kronecker_product(*factors)
        reps[i,j]=sp.SparseMatrix(D*total*J)
    return J,D,labels,reps


def coupled(N,reps):
    d=next(iter(reps.values())).rows
    out=sp.zeros(N*d,N*d)
    for i in range(N):
      for j in range(N):
        out+=sp.kronecker_product(E(N,i,j),reps[j,i])
    return sp.SparseMatrix(out)


def check_model(N,k,sigma,full_hom=False):
    started=time.time()
    kind='symmetric' if sigma==1 else 'exterior'
    print('\nMODEL',N,k,kind,flush=True)
    x,s=sp.symbols('x s')
    J,D,labels,reps=generators(N,k,sigma)
    d=J.cols;C=coupled(N,reps);Iq=sp.eye(N*d)
    J0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),J))
    D0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),D))
    omega=sum((perm_matrix(N,k+1,0,j) for j in range(1,k+1)),sp.zeros(N**(k+1)))
    assert_zero(omega*J0-J0*C,'mixed Casimir intertwines embedding')
    lm=sp.Integer(sigma*k);lo=sp.Integer(-sigma);c=lm+lo
    assert_zero(C*C-c*C-lm*(-lo)*Iq,'Pieri minimal polynomial')
    Qm=sp.SparseMatrix((C-lo*Iq)/(lm-lo));Qo=sp.SparseMatrix(Iq-Qm)
    assert_zero(Qm*Qm-Qm,'main channel projector')
    dim_main=int(sp.trace(Qm));dim_other=int(sp.trace(Qo))
    expected=math.comb(N+k,k+1) if sigma==1 else math.comb(N,k+1)
    assert dim_main==expected and dim_other==N*d-expected
    print('CHANNEL DIMENSIONS',dim_main,dim_other,flush=True)
    # Polynomial monodromy on the full tensor-space embedding, no compression only.
    L=J0
    for j in range(k,0,-1):
        L=(x+sigma*(j-1))*L+perm_matrix(N,k+1,0,j)*L
    f=sp.prod(x+sigma*r for r in range(1,k))
    assert_zero(L-J0*(f*(x*Iq+C)),'full all-x fused evaluation monodromy')
    # Crossing V(a) past the k-string in order 1,2,...,k.
    Fraw=J0
    for j in range(1,k+1):
        Fraw=(s-sigma*(j-1))*Fraw+perm_matrix(N,k+1,0,j)*Fraw
    scalar=sp.prod(s-sigma*r for r in range(k-1))
    F=(s-c)*Iq+C
    assert_zero(Fraw-J0*(scalar*F),'full all-s fused crossing and scalar factor')
    print('RAW COMMON SCALAR',str(sp.factor(scalar)),flush=True)
    print('MINIMAL R EIGENVALUES',str(s+sigma),str(s-sigma*k),flush=True)
    # First auxiliary space: complete degree-two polynomial monodromy.
    A=sp.SparseMatrix(sp.kronecker_product(perm_matrix(N,2,0,1),sp.eye(d)))
    B=sp.zeros(N*N*d)
    for i in range(N):
      for j in range(N):
        B+=sp.kronecker_product(E(N,i,j),sp.eye(N),reps[j,i])
    B=sp.SparseMatrix(B)
    C0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),C))
    Iaux=sp.eye(N*N*d)
    assert_zero(A*B-C0*A,'auxiliary identity AB=CA')
    assert_zero(B*A-A*C0,'auxiliary identity BA=AC')
    assert_zero(C0*(A+B)-(A+B)*C0,'level-one commutator')
    F0=(s-c)*Iaux+C0
    M0=(C0-s*Iaux)*A
    Mr0=A*(C0-s*Iaux)
    assert_zero(F0*M0-Mr0*F0,'all-s level-two intertwining coefficient')
    assert_zero(F0*(A+B)-(A+B)*F0,'all-s level-one intertwining coefficient')
    # The leading coefficient is I and commutes automatically.
    # Direct kernel/source and image/target invariance at each singular point.
    degenerations=[]
    for sval,ker,im,kname,iname in [(-sigma,Qm,Qo,'main','other'),(sigma*k,Qo,Qm,'other','main')]:
        R=sp.SparseMatrix(F.subs(s,sval));kr=int(sp.trace(ker));rr=int(sp.trace(im))
        assert R.rank()==rr
        assert_zero(R*ker,'kernel at s='+str(sval))
        assert_zero((Iq-im)*R,'image at s='+str(sval))
        K0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),ker))
        U0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),im))
        src=(C0-sval*Iaux)*A;tgt=A*(C0-sval*Iaux)
        assert_zero((Iaux-K0)*(A+B)*K0,'source kernel level-one invariance')
        assert_zero((Iaux-K0)*src*K0,'source kernel level-two invariance')
        assert_zero((Iaux-U0)*(A+B)*U0,'target image level-one invariance')
        assert_zero((Iaux-U0)*tgt*U0,'target image level-two invariance')
        # Neither complementary gl-channel is a Yangian submodule.
        reverse_src=K0*src*(Iaux-K0)
        reverse_tgt=U0*tgt*(Iaux-U0)
        witness_src=next(((i,j,str(v)) for (i,j),v in reverse_src.todok().items() if v!=0),None)
        witness_tgt=next(((i,j,str(v)) for (i,j),v in reverse_tgt.todok().items() if v!=0),None)
        assert witness_src is not None and witness_tgt is not None
        print('NONSPLIT WITNESSES',sval,witness_src,witness_tgt,flush=True)
        degenerations.append({'s':sval,'rank':rr,'kernel_dimension':kr,'kernel_channel':kname,'image_channel':iname,'source_nonsplit_witness':witness_src,'target_nonsplit_witness':witness_tgt})
    # Complete Hom condition on the two gl-isotypic channels.
    t,u=sp.symbols('t u')
    T0=sp.kronecker_product(sp.eye(N),t*Qm+u*Qo)
    residual=T0*M0-Mr0*T0
    factors={str(sp.factor(v)) for v in residual.todok().values() if sp.expand(v)!=0}
    relation=(s-lm)*t-(s-lo)*u
    ratios={str(sp.factor(v/relation)) for v in residual.todok().values() if sp.expand(v)!=0}
    assert all(not sp.sympify(r).has(s,t,u) for r in ratios)
    print('HOM CONDITION',str(sp.expand(relation))+' = 0',flush=True)
    print('HOM NONZERO CONSTANT MULTIPLIERS',sorted(ratios),flush=True)
    if full_hom:
      hom_samples={}
      for sval in sorted(set([-sigma,sigma*k,0,7])):
        hom_samples[str(sval)]=compute_full_hom(N,d,A,B,C0,sval)
        assert hom_samples[str(sval)]==1
      print('FULL UNRESTRICTED HOM DIMENSIONS',hom_samples,flush=True)
    else:
      hom_samples={}
    return {'N':N,'k':k,'kind':kind,'W_dimension':d,'main_dimension':dim_main,'other_dimension':dim_other,'evaluation_parameters':['b'+('' if j==0 else ('-'+str(j) if sigma==1 else '+'+str(j))) for j in range(k)],'s':'b-a','raw_common_scalar':str(sp.factor(scalar)),'R_formula':'(s-'+str(c)+') I + Omega','eigenvalue_main':str(s+sigma),'eigenvalue_other':str(s-sigma*k),'degenerations':degenerations,'Hom_condition':str(sp.expand(relation))+'=0','full_Hom_samples':hom_samples,'elapsed_seconds':round(time.time()-started,3)}


def compute_full_hom(N,d,A,B,C0,sval):
    """Solve all coefficient equations for an arbitrary (N*d)^2-entry T over QQ."""
    n=N*d;I=sp.eye(N*n)
    src=[A+B,(C0-sval*I)*A]
    tgt=[A+B,A*(C0-sval*I)]
    # Column-major vectorization: vec(T S-U T)=(S^T⊗I-I⊗U)vec(T).
    blocks=[]
    In=sp.eye(n)
    for S,U in zip(src,tgt):
      for i in range(N):
        for j in range(N):
          Sb=S[i*n:(i+1)*n,j*n:(j+1)*n]
          Ub=U[i*n:(i+1)*n,j*n:(j+1)*n]
          blocks.append(sp.kronecker_product(Sb.T,In)-sp.kronecker_product(In,Ub))
    system=sp.SparseMatrix.vstack(*[sp.SparseMatrix(b) for b in blocks])
    from sympy.polys.matrices import DomainMatrix
    domain=DomainMatrix.from_Matrix(system).convert_to(sp.QQ)
    null=domain.nullspace()
    result=null.shape[0]
    print('FULL HOM',n,'s',sval,'system',system.shape,'nullity',result,flush=True)
    return result


def contraction_check():
    N=3;k=2;sigma=-1
    J,D,labels,reps=generators(N,k,sigma)
    # Hodge map Λ²V -> V*⊗det V: e12->e3*, e13->-e2*, e23->e1*.
    H=sp.Matrix([[0,0,1],[0,-1,0],[1,0,0]])
    C=coupled(N,reps);H0=sp.kronecker_product(sp.eye(N),H)
    cap=sp.zeros(N*N)
    for i in range(N):
      for j in range(N):cap[i*N+i,j*N+j]=1
    assert_zero(H0*C*H0.inv()-(sp.eye(9)-cap),'Hodge conjugation Omega=I-C_contract')
    assert cap.rank()==1 and cap*cap==3*cap
    s=sp.symbols('s')
    F=(s+1)*sp.eye(9)+C
    assert_zero(H0*F*H0.inv()-((s+2)*sp.eye(9)-cap),'fused R equals (s+2)I-C_contract')
    # Original mixed convention barR(t)=-(t+3/2)I+C.
    assert_zero(H0*F*H0.inv()+(-(s+sp.Rational(1,2)+sp.Rational(3,2))*sp.eye(9)+cap),'barR(t)=-fusedR(s) at t=s+1/2')
    return {'hodge_matrix':str(H),'Omega':'I-C','minimal_R':'(s+2)I-C','mixed_argument':'t=s+1/2','determinant_projector':'C/3','rank_at_s_minus2':1,'R_at_s_minus2':'-C'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--full-hom',action='store_true');p.add_argument('--extra',action='store_true');p.add_argument('--output',default='fusion_results.json');args=p.parse_args()
    models=[(3,1,1),(3,2,-1),(3,2,1)]
    if args.extra:models.extend([(4,3,-1),(3,3,1),(4,2,-1),(2,3,1)])
    results=[check_model(*m,full_hom=args.full_hom and m[0]==3 and m[1]<=2) for m in models]
    data={'convention':'R(s)=sI+P; L_a(z)=I+P/(z-a); source L_V(a)L_W(b), target L_W(b)L_V(a); s=b-a','models':results,'contraction':contraction_check(),'sympy_version':sp.__version__}
    Path(args.output).write_text(json.dumps(data,indent=2))
    print('\nALL EXACT FUSION CHECKS PASSED',flush=True)

if __name__=='__main__':main()
