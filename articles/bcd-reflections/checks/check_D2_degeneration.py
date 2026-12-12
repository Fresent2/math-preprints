#!/usr/bin/env python3
"""Exact orthogonal D2 degeneration. Run with Python 3 and SymPy.

The source family is AACDFR arXiv:math/0304150v3, Prop. 3.1 D2.
All calculations use R(s)=I-P/s+Q/(s-kappa), kappa=N/2-1.
"""
from __future__ import annotations

import json
from pathlib import Path
import sympy as sp


def zero(m):
    return all(sp.cancel(x) == 0 for x in m)


def tensors(n, b):
    p = sp.zeros(n*n)
    for i in range(n):
        for j in range(n):
            p[j*n+i, i*n+j] = 1
    q = sp.zeros(n*n)
    bi = b.inv()
    for i in range(n):
        for j in range(n):
            e = sp.zeros(n); e[i,j] = 1
            f = sp.zeros(n); f[j,i] = 1
            q += sp.kronecker_product(bi*e.T*b, f)
    return p, q


def check_dimension(n):
    u, v, e, t = sp.symbols('u v e t')
    kappa = sp.Rational(n,2)-1
    d = (kappa-1)/2
    x, y = -d-e, -d+e
    b = sp.eye(n)
    for i in range(4):
        for j in range(4):
            b[i,j] = int((i+2) % 4 == j)
    j = sp.Matrix([[0,1],[-1,0]])
    nil = sp.zeros(n); nil[:2,2:4] = j
    a = sp.eye(n)[:,3]
    bb = sp.eye(n)[:,1]-sp.eye(n)[:,2]
    pvec, qvec = nil*a, nil*bb
    assert nil*nil == sp.zeros(n)
    assert b.inv()*nil.T*b == -nil
    g = sp.eye(n)+t*nil
    assert g.T*b*g == b
    assert (a.T*b*a)[0] == 0
    assert (bb.T*b*bb)[0] == 0
    assert (a.T*b*bb)[0] == 1
    alpha, beta = -2*u/(x+u), -2*u/(y+u)
    known = sp.eye(n)+alpha*a*bb.T*b+beta*bb*a.T*b
    limit = -nil*known*nil
    coefficient = (g*known*(sp.eye(n)-t*nil)).applyfunc(lambda z:sp.expand(z).coeff(t,2))
    assert zero(coefficient-limit)
    h = -(u+x)*(u+y)/(2*u)
    target = (u-d)*(pvec*qvec.T*b+qvec*pvec.T*b)+e*(pvec*qvec.T*b-qvec*pvec.T*b)
    assert zero(h*limit-target)
    assert target*target == sp.zeros(n)
    p,q = tensors(n,b)
    eye = sp.eye(n*n)
    def rpoly(s):
        return s*(s-kappa)*eye-(s-kappa)*p+s*q
    def residual(ku,kv):
        k1=sp.kronecker_product(ku,sp.eye(n))
        k2=sp.kronecker_product(sp.eye(n),kv)
        ra,rb=rpoly(u-v),rpoly(u+v)
        return (ra*k1*rb*k2-k2*rb*k1*ra).applyfunc(sp.expand)
    res=residual(target,target.subs(u,v))
    assert zero(res)
    known_polynomial=((u+x)*(u+y)*known).applyfunc(sp.cancel)
    known_residual=residual(known_polynomial,known_polynomial.subs(u,v))
    assert zero(known_residual)
    wrong=target.subs(u,u+1)
    bad=residual(wrong,wrong.subs(u,v))
    witness=next((str(sp.factor(z)) for z in bad if sp.expand(z)!=0),None)
    assert witness is not None
    return {'N':n,'kappa':str(kappa),'source_D2_full_residual':'PASS','degeneration':'PASS','full_residual':'PASS','negative_control_first_residual':witness}


if __name__=='__main__':
    rows=[check_dimension(n) for n in (4,5,6)]
    for row in rows:
        print(f"PASS orthogonal D2 N={row['N']}: source full residual, isometry degeneration, target full residual")
        print(f"NEGATIVE D2 shifted center N={row['N']}: {row['negative_control_first_residual']}")
    print(json.dumps(rows,indent=2))
