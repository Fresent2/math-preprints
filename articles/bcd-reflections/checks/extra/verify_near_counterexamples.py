#!/usr/bin/env python3
"""Adversarial centralizer-only candidates, separate from the stable main suite.

When copied to code/extra, imports bcd_common.py from code. Each candidate has
correct leading data, is singular, and lies in the full leading centralizer,
but must fail the full reflection equation. All residual witnesses are exact
polynomials in independent u,v, after multiplying the candidate by a scalar
power of its own variable. No matrix entry is numerically sampled.
"""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve()
candidates=[here.parent.parent,
            here.parents[2]/'output'/'BCD_Singular_Reflection_Research'/'code']
code_dir=next((p for p in candidates if (p/'bcd_common.py').is_file()),None)
if code_dir is None:
    raise RuntimeError('Place this script under code/extra next to ../bcd_common.py.')
sys.path.insert(0,str(code_dir))
import sympy as s
from bcd_common import form,tensors,supported,reflection_residual,first_witness,is_zero

u,v=s.symbols('u v')


def centralizer_check(n,eps,M,X):
    P,Q,_,_=tensors(form(n,eps));I=s.eye(n)
    M1=s.kronecker_product(M,I)
    H=(Q-P)*M1+M1*(Q-P)
    X2=s.kronecker_product(I,X)
    assert is_zero(H*X2-X2*H)


def record(name,n,eps,M,X,expected_rank,expected_square_zero):
    assert s.expand(X.det())==0
    assert X.rank()==expected_rank
    assert is_zero(X*X)==expected_square_zero
    centralizer_check(n,eps,M,X)
    res=reflection_residual(X,X.subs(u,v),u,v,eps)
    witness=first_witness(res)
    assert witness is not None, 'The deliberately incorrect full-RE candidate passed.'
    print(f'PASS stress candidate {name}: necessary leading/centralizer/singularity conditions hold; full RE is rejected')
    print('POLYNOMIAL WITNESS',witness)
    return {'name':name,'N':n,'epsilon':eps,'leading_rank':M.rank(),
            'generic_rank':expected_rank,'square_zero':expected_square_zero,
            'leading_centralizer':'passed','singularity':'passed',
            'full_reflection_equation':'rejected as required',
            'witness_row':witness[0],'witness_column':witness[1],
            'witness_polynomial':str(witness[2])}


def so4_extra_semisimple():
    n=4;eps=1;J=s.Matrix([[0,1],[-1,0]])
    M=supported(n,eps,s.eye(2));D=s.diag(J,J)
    # Original rational candidate: M+(D+iI)/u.
    X=u*M+D+s.I*s.eye(n)
    assert X.diff(u)==M and M.rank()==2
    row=record('so4 extra semisimple generator',n,eps,M,X,3,False)
    res=reflection_residual(X,X.subs(u,v),u,v,eps)
    exact=-2*s.I*(u-v)*(u-v-1)*(u+v-1)
    assert s.expand(res[0,1]-exact)==0
    row['decisive_component']=str(exact)
    return row


def so3_nonisotropic_w():
    n=3;eps=1;G=form(n,eps);a=s.eye(n)[:,0];w=s.eye(n)[:,1]
    M=a*(a.T*G);N=a*(w.T*G)-w*(a.T*G)
    assert (w.T*G*w)[0]==1 and N*N==-M
    # Original rational candidate: M+N/u.
    X=u*M+N
    assert X.diff(u)==M and X*X==-M and X*X*X==s.zeros(n)
    return record('so3 nonisotropic rank-one-leading direction',n,eps,M,X,2,False)


def sp4_moving_isotropic_image():
    n=4;eps=-1;G=form(n,eps);E=s.eye(n)
    a=E[:,0];p=E[:,1];q=E[:,3]
    alpha=a.T*G;M=a*alpha
    N=lambda w:a*(w.T*G)-w*alpha
    assert (p.T*G*q)[0]==1 and (a.T*G*p)[0]==0 and (a.T*G*q)[0]==0
    wpoly=u*p+q;zpoly=v*p+q
    assert (wpoly.T*G*zpoly)[0]==u-v
    assert s.kronecker_product(wpoly,zpoly)-s.kronecker_product(zpoly,wpoly)!=s.zeros(n*n,1)
    # Original rational candidate: M+N_p/u+N_q/u^2.
    X=u*u*M+u*N(p)+N(q)
    assert X.diff(u,2)/2==M and X*X==s.zeros(n)
    row=record('sp4 moving individually isotropic image',n,eps,M,X,2,True)
    row['cross_parameter_pairing_original']='(u-v)/(u^2*v^2)'
    return row


if __name__=='__main__':
    rows=[so4_extra_semisimple(),so3_nonisotropic_w(),sp4_moving_isotropic_image()]
    print(json.dumps(rows,indent=2))
    print('ALL THREE NEAR-COUNTEREXAMPLES REJECTED BY FULL POLYNOMIAL RESIDUALS')
