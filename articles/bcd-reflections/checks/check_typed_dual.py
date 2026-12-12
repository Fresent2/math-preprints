#!/usr/bin/env python3
"""Exact bare categorical dual and common-ray mixed obstruction checks."""
import json
import sympy as s
from check_D2_degeneration import tensors, zero


def partial_transpose_second(a, n, form):
    bi=form.inv()
    out=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            block=a[i*n:(i+1)*n,j*n:(j+1)*n]
            out[i*n:(i+1)*n,j*n:(j+1)*n]=bi*block.T*form
    return out


def check(n,epsilon):
    k=s.Rational(n,2)-epsilon
    a,b,z=s.symbols('a b z')
    form=s.zeros(n)
    half=n//2
    for i in range(half):
        form[i,half+i]=1
        form[half+i,i]=epsilon
    if n%2: form[n-1,n-1]=1
    p,q=tensors(n,form)
    eye=s.eye(n*n)
    def r(x): return eye-p/x+q/(x-k)
    def c(x): return 1-x**-2
    assert zero(r(z)*r(-z)-c(z)*eye)
    dual=partial_transpose_second(r(-z)/c(z),n,form)
    assert zero(dual-r(z+k)/c(z))
    m=s.zeros(n); m[0,half]=1
    sigma=epsilon
    assert m*m==s.zeros(n)
    assert form.inv()*m.T*form==sigma*m
    m1=s.kronecker_product(m,s.eye(n))
    m2=s.kronecker_product(s.eye(n),m)
    zz=s.kronecker_product(m,m)
    contraction=m1*q*m2
    assert contraction!=s.zeros(n*n)
    tau=epsilon*sigma
    left=r(a)*m1*r(b)*m2
    right=m2*r(b+k)*m1*r(a+k)
    predicted_left=zz-p*zz/a+(1-tau/a)*contraction/(b-k)
    predicted_right=zz-p*zz/(a+k)+(1-tau/(a+k))*contraction/b
    assert zero(left-predicted_left)
    assert zero(right-predicted_right)
    raw=c(a)*c(b)*left-right
    witness=next(s.factor(x) for x in raw if s.cancel(x)!=0)
    pole_polynomial=(a**3*(a+k)*(c(a)*(zz-p*zz/a)-(zz-p*zz/(a+k)))).applyfunc(s.cancel)
    assert zero(pole_polynomial.subs(a,0)-k*p*zz)
    general_z=s.kronecker_product(s.diag(*range(1,n+1)),s.ones(n))
    pole=(a**3*(c(a)*r(a)*general_z-general_z*r(a+k))).applyfunc(s.cancel)
    assert zero(pole.subs(a,0)-p*general_z)
    return dict(N=n,epsilon=epsilon,kappa=str(k),categorical_dual='PASS',surviving_Q_expansion='PASS',general_asymptotic_pole='PASS',mixed_no_go='PASS',first_nonzero_residual=str(witness))


def universal_pole_certificate():
    # Coefficient identity in the formal I,P,Q span, valid for arbitrary Z.
    a=s.symbols('a');k=s.symbols('kappa',nonzero=True)
    left=[a**3*(1-a**-2),-a**2*(1-a**-2),a**3*(1-a**-2)/(a-k)]
    right=[a**3,-a**3/(a+k),a**2]
    assert [s.limit(x,a,0) for x in left]==[0,1,0]
    assert [s.limit(x,a,0) for x in right]==[0,0,0]
    print('PASS universal mixed-pole certificate: a^3[c(a)R(a)Z-ZR(a+kappa)] at a=0 equals PZ for arbitrary Z')


if __name__=='__main__':
    universal_pole_certificate()
    rows=[check(3,1),check(4,1),check(4,-1)]
    for row in rows:
        print(f"PASS typed dual N={row['N']} eps={row['epsilon']}: inverse transpose, surviving contraction, mixed pole")
        print(f"NEGATIVE bare same-origin mixed rank-one candidate N={row['N']} eps={row['epsilon']}: {row['first_nonzero_residual']}")
    print(json.dumps(rows,indent=2))
