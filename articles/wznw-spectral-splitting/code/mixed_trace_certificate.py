"""Finite-field certificate of the mixed trace on all shared parity roots.
The roots themselves need not be in the prime field. An operator on the
squarefree common spectral subspace is invertible iff its scalar on every
root over the algebraic closure is nonzero.
"""
import sys,time
import numpy as np
import sympy as S
from perturb import Jets
from kondo import kblock
from certify import cp,mm,ev,null,inv,rref

def parity(bs,p):
    d=len(bs); ids={w:i for i,w in enumerate(bs)}
    plus=[];minus=[]; wp=[];wm=[]; half=pow(2,-1,p)
    for i,w in enumerate(bs):
        j=ids[tuple(sorted((r,2-t) for r,t in w))]
        if j<i:continue
        v=np.zeros(d,dtype=np.int64);v[i]=1
        if i==j:plus.append(v);wp.append(v.copy())
        else:
            v[j]=1;plus.append(v.copy());wp.append(v*half%p)
            v[j]=-1;minus.append(v%p);wm.append(v*half%p)
    return np.array(plus).T,np.array(minus).T,np.array(wp),np.array(wm)

def common(A,g,p):
    d=len(A);e=g.degree()
    if d==e:
        I=np.eye(d,dtype=np.int64);return I,I,A
    M=ev(g,A,p);V=null(M,p);W=null(M.T,p)
    assert V.shape[1]==W.shape[1]==e
    L=mm(inv(mm(W.T,V,p),p),W.T,p)
    T=mm(mm(L,A,p),V,p)
    assert np.array_equal(mm(A,V,p),mm(V,T,p))
    return V,L,T

def resonant(T,U,X,g,p):
    # D = divided difference of g between T and U, applied to X.
    # Horner recurrence: derivative of polynomial of a block upper triangular matrix.
    R=np.zeros_like(T);D=np.zeros_like(X);I=np.eye(len(T),dtype=np.int64)
    for c in g.all_coeffs():
        D=(mm(D,U,p)+mm(R,X,p))%p
        R=(mm(R,T,p)+int(c)*I)%p
    out=mm(inv(ev(g.diff(),T,p),p),D,p)
    assert np.array_equal(mm(T,out,p),mm(out,U,p))
    return out

def rank(A,p):return len(rref(A,p)[1])

def run(n,a,p):
    tic=time.time();j=Jets(a,2,p);bs,A=j.block(n,n);K=kblock(j,n,n,bs)
    A0,A1=[np.array(M.tolist(),dtype=np.int64) for M in A[:2]]
    B0,B1=[np.array(M.tolist(),dtype=np.int64) for M in K[1:]]
    assert not np.array(K[0].tolist(),dtype=np.int64).any()
    j.J.cache_clear();j.L.cache_clear();j.bracket.cache_clear()
    P,M,Lp,Lm=parity(bs,p); dp,dm=P.shape[1],M.shape[1]
    assert not (mm(mm(Lp,A0,p),M,p)).any() and not (mm(mm(Lm,A0,p),P,p)).any()
    assert not (mm(mm(Lp,B0,p),M,p)).any() and not (mm(mm(Lm,B0,p),P,p)).any()
    Ap=mm(mm(Lp,A0,p),P,p);Am=mm(mm(Lm,A0,p),M,p)
    f,h=cp(Ap,p),cp(Am,p)
    assert S.gcd(f,f.diff()).degree()==0 and S.gcd(h,h.diff()).degree()==0
    g=S.gcd(f,h).monic();e=g.degree()
    assert e==dm,('not full pairing at specialization',n,e,dm)
    Vp,Wp,Tp=common(Ap,g,p);Vm,Wm,Tm=common(Am,g,p)
    P=mm(P,Vp,p);M=mm(M,Vm,p);Lp=mm(Wp,Lp,p);Lm=mm(Wm,Lm,p)
    def off(C):
        X=resonant(Tp,Tm,mm(mm(Lp,C,p),M,p),g,p)
        Y=resonant(Tm,Tp,mm(mm(Lm,C,p),P,p),g,p)
        # diagonal resonant coefficients vanish by the Weyl selection rule
        assert not resonant(Tp,Tp,mm(mm(Lp,C,p),P,p),g,p).any()
        assert not resonant(Tm,Tm,mm(mm(Lm,C,p),M,p),g,p).any()
        return X,Y
    X,Y=off(A1);U,V=off(B1)
    assert np.array_equal(mm(X,V,p),mm(U,Y,p)),('commuting plus',n)
    assert np.array_equal(mm(Y,U,p),mm(V,X,p)),('commuting minus',n)
    # Joint eigenvalue matching on each common root: B0 commutes with A0,
    # and nonzero resonant A1 intertwines the two B0 actions.
    Cp=mm(mm(Lp,B0,p),P,p);Cm=mm(mm(Lm,B0,p),M,p)
    assert np.array_equal(mm(Cp,X,p),mm(X,Cm,p))
    trace=(mm(X,V,p)+mm(U,Y,p))%p
    N2=(2*mm(U,V,p))%p
    assert np.array_equal(mm(Tp,trace,p),mm(trace,Tp,p))
    rt=rank(trace,p);rn=rank(N2,p)
    assert rt==rn==e,(n,rt,rn,e)
    print(f'grade {n} dim {dp+dm} plus {dp} minus {dm} common {e} '
          f'mixed trace rank {rt} Kondo norm rank {rn} seconds {time.time()-tic:.2f}',flush=True)
    return e

if __name__=='__main__':
    nmax=int(sys.argv[1]) if len(sys.argv)>1 else 8
    a=int(sys.argv[2]) if len(sys.argv)>2 else 2
    p=int(sys.argv[3]) if len(sys.argv)>3 else 100003
    start=int(sys.argv[4]) if len(sys.argv)>4 else 3
    assert S.isprime(p) and p>2*nmax+1
    print('momentum',a,'prime',p,flush=True)
    total=sum(run(n,a,p) for n in range(start,nmax+1))
    print('all common roots passed; total degrees',total,flush=True)
