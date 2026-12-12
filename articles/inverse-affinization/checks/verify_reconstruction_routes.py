#!/usr/bin/env python3
"""Regular-point differentiation: exact identity and a failed naive converse.

The counterexample is to identifying raw K'(1) with a constant reflector,
not to inverse affinization up to the allowed spectral gauges.
"""
import json
import sympy as s
from reflection_braided import raw_braid,hecke,residual,constant_residual,is_zero,gauge
from reflection_unbraided import residual as original_residual

def main():
    q,u,v=s.symbols('q u v',nonzero=True)
    K=s.diag(u*u,1,1);Kv=K.subs(u,v);A=K.diff(u).subs(u,1)
    assert K.subs(u,1)==s.eye(3)
    assert is_zero(residual(K,Kv,q,u,v))
    assert is_zero(original_residual(K,Kv,q,u,v))
    T=hecke(3,q);B=raw_braid(3,q,u)
    M=s.kronecker_product(s.eye(3),K)
    H=s.kronecker_product(s.eye(3),A)
    D=B*M*B*H-H*B*M*B+2*u*(q-1/q)*(T*M-M*T)
    assert is_zero(D)
    C=constant_residual(A,q)
    assert not is_zero(C)
    assert s.cancel(C[3,1]+4*(q-1/q))==0
    assert is_zero(gauge(K,u,2)/u**2-s.eye(3))
    # Check the differentiated formula with the known normalized family,
    # independently of the diagonal negative control.
    a=s.symbols('alpha')
    E=s.diag(0,0,1);E[2,0]=1
    F=(u-1/u)/(a-u)
    J=s.eye(3)+F*E;A0=2*E/(a-1)
    M=s.kronecker_product(s.eye(3),J)
    H=s.kronecker_product(s.eye(3),A0)
    assert is_zero(B*M*B*H-H*B*M*B+2*u*(q-1/q)*(T*M-M*T))
    print(json.dumps({'sympy':s.__version__,'raw_regular_K':'diag(u^2,1,1)',
      'raw_derivative':'diag(2,0,0)',
      'braided_and_original_unbraided_residuals':True,
      'differentiated_identity_diagonal_example':True,
      'differentiated_identity_symbolic_idempotent_family':True,
      'derivative_constant_CRE_nonzero_component':'C(A0)_(21;12)=-4*(q-q^-1)',
      'allowed_gauge_returns_identity':True,
      'conclusion':'Regularity alone does not make raw Kprime(1) a constant reflector.'},indent=2))

if __name__=='__main__':main()
