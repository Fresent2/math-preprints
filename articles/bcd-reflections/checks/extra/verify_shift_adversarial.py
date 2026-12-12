#!/usr/bin/env python3
"""Derive the pencil centre from a free delta in the full tensor residual."""
import json
import sympy as s
from verify_D2_degeneration import tensors, zero


def check(n,eps):
    u,v,delta,c=s.symbols('u v delta c')
    k=s.Rational(n,2)-eps
    d=(k-1)/2
    g=s.eye(n) if eps==1 else s.zeros(n)
    if eps==1:
        for i in range(4):
            for j in range(4):
                g[i,j]=int((i+2)%4==j)
        dual=2
    else:
        dual=n//2
        for i in range(dual):
            g[i,dual+i]=1
            g[dual+i,i]=-1
    assert g.T==eps*g
    p,q=tensors(n,g)
    eye=s.eye(n*n)
    def rp(z): return z*(z-k)*eye-(z-k)*p+z*q
    def kk(z):
        a=s.zeros(n)
        a[:2,dual:dual+2]=s.Matrix([[z-delta,c],[-c,2*(z-delta)]])
        return a
    x1=s.kronecker_product(kk(u),s.eye(n))
    y2=s.kronecker_product(s.eye(n),kk(v))
    res=(rp(u-v)*x1*rp(u+v)*y2-y2*rp(u+v)*x1*rp(u-v)).applyfunc(s.expand)
    entry=s.factor(res[0,dual*n+dual+1])
    expected=2*c*(d-delta)*(u-v)*(u+v)*(u-v-k)
    assert s.expand(entry-expected)==0
    assert zero(res.subs(delta,d))
    assert not zero(res.subs(delta,d+1))
    return dict(N=n,epsilon=eps,kappa=str(k),required_centre=str(d),free_centre_witness=str(entry),correct_centre='PASS',wrong_centre_rejected='PASS')


def check_impostors(eps):
    n=6
    u,v=s.symbols('u v')
    k=s.Rational(n,2)-eps
    d=(k-1)/2
    g=s.zeros(n)
    for i in range(3): g[i,3+i]=1; g[3+i,i]=eps
    p,q=tensors(n,g)
    eye=s.eye(n*n)
    rp=lambda z:z*(z-k)*eye-(z-k)*p+z*q
    def residual(ku,kv):
        x=s.kronecker_product(ku,s.eye(n));y=s.kronecker_product(s.eye(n),kv)
        return (rp(u-v)*x*rp(u+v)*y-y*rp(u+v)*x*rp(u-v)).applyfunc(s.expand)
    sym=s.diag(1,2,3)
    skew=s.Matrix([[0,1,0],[-1,0,0],[0,0,0]])
    ku=s.zeros(n);ku[:3,3:6]=(u-d)*sym+skew
    res=residual(ku,ku.subs(u,v))
    witness=s.factor(res[2*n+2,3*n+4])
    expected=3*(u-v)*(u-v-k)*(u+v)*(u+v-k)
    assert s.expand(witness-expected)==0
    projector=s.diag(1,1,1,0,0,0)
    bad=residual(projector,projector)
    nonnilpotent=next(s.factor(z) for z in bad if z!=0)
    return dict(N=n,epsilon=eps,rank_three_mixed_parity_witness=str(witness),nonnilpotent_projector_witness=str(nonnilpotent),both_rejected='PASS')


if __name__=='__main__':
    print(json.dumps(dict(centres=[check(n,e) for n,e in [(4,1),(5,1),(6,1),(4,-1),(6,-1)]],impostors=[check_impostors(1),check_impostors(-1)]),indent=2))
