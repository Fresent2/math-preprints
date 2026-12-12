#!/usr/bin/env python3
"""Recheck inherited crossing examples, the finite gauge and singular limits.

These examples are prior project results, not new discoveries of this run.
The arbitrary-N statements follow from the general theorems in the paper.
"""
import json
import sympy as s
from reflection_braided import constant_residual,is_zero,gauge,residual
from reflection_unbraided import residual as original

def main():
    q,u,v,a,c,eps=s.symbols('q u v alpha c epsilon',nonzero=True)
    Q=s.zeros(4);Q[2,0]=Q[1,3]=1
    H=s.diag(0,0,1,1)+Q
    assert Q*Q==s.zeros(4) and H*H==H
    assert is_zero(constant_residual(Q,q)) and is_zero(constant_residual(H,q))
    h=u-1/u
    U=s.eye(4)+c*h*Q
    V=s.eye(4)+h/(a-u)*H
    assert is_zero(original(U,U.subs(u,v),q,u,v))
    assert is_zero(original(V,V.subs(u,v),q,u,v))
    assert s.cancel(U.det()-1)==0
    assert s.cancel(V.det()-((a-1/u)/(a-u))**2)==0
    Vzero=s.eye(4)-h/u*H
    B=gauge(Vzero,u,2)
    assert is_zero(B-(s.eye(4)-h*Q.T))
    D=s.diag(-c,1,1,-c)
    assert is_zero(D.inv()*B.T*D-U)
    Reg=Q+eps/h*s.eye(4)
    assert is_zero(original(Reg,Reg.subs(u,v),q,u,v))
    assert s.cancel(Reg.det()-(eps/h)**4)==0
    assert Reg.subs(eps,0)==Q
    records=[]
    for n in range(4,9):
        for r in range(2,n//2+1):
            W=s.zeros(n)
            for j in range(1,r): W[2*r-j-1,j-1]=1
            W[r-1,2*r-1]=1
            assert W*W==s.zeros(n) and W.rank()==r
            assert is_zero(constant_residual(W,q))
            A=s.diag(*([0]*r+[1]*(n-r)))+W
            assert A*A==A and is_zero(constant_residual(A,q))
            records.append({'N':n,'rank':r,'constant_nilpotent_CRE':True,
                            'idempotent_seed_CRE':True,'crossing_pair':[[1,2*r-1],[r,2*r]]})
    print(json.dumps({'sympy':s.__version__,
      'inherited_N4_full_unbraided_U_and_V':True,
      'finite_alpha_zero_exact_RV_gauge':True,
      'singular_regularization_full_unbraided':True,
      'determinants_and_specialization':True,
      'higher_dimension_rank_families':records,
      'provenance':'Inherited prior project examples; arbitrary-N inclusion proved by the new complete classification.'},indent=2))

if __name__=='__main__':main()
