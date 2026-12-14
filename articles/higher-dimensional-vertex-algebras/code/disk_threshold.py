"""Certified norm transition for two collinear 3D massless scalar balls.

All assertions of the certificate use integer or Fraction arithmetic only.
The CLI's --estimate option uses floats only to locate a candidate interval.
"""
from math import comb
from fractions import Fraction as Q
import argparse

def estimate():
    import numpy as np
    n=55
    a=.5
    def margin(r):
        U=np.array([[r**.5*comb(m,k)*a**(m-k)*r**k if k<=m else 0
                     for k in range(n)] for m in range(n)])
        C=np.array([[r*comb(j+k,k)*(-r)**(j+k) for j in range(n)] for k in range(n)])
        return [np.linalg.eigvalsh(2*U[i::2].T@U[i::2]+C)[-1]-1 for i in (0,1)]
    l,h=.25,1/3
    for _ in range(49):
        m=(l+h)/2
        if max(margin(m))>0:
            h=m
        else:
            l=m
    return l,h,margin(l)

if __name__=="__main__" and "--estimate" in __import__("sys").argv:
    print(estimate())
    raise SystemExit


def finite(r, K, scale, parity):
    """Return floor(scale * D[parity]) entrywise, never using floats."""
    p,b=r.numerator,r.denominator
    if b%2:
        p,b=2*p,2*b
    n=K+1
    powers=[b**j for j in range(2*K+2)]
    D=[[0]*n for _ in range(n)]
    for m in range(parity,n,2):
        row=[comb(m,j)*(b//2)**(m-j)*(p**j)*powers[K-m] for j in range(m+1)]
        for j,v in enumerate(row):
            for k in range(j+1):
                D[j][k]+=2*v*row[k]
    ht=[(-p)**j*powers[2*K-j] for j in range(2*K+1)]
    for j in range(n):
        for k in range(j+1):
            h=comb(j+k,j)*ht[j+k]
            D[j][k]=D[k][j]=(scale*p*(D[j][k]+h))//powers[2*K+1]
    return D


def square(Z):
    n=len(Z)
    R=[[0]*n for _ in range(n)]
    for i,a in enumerate(Z):
        for j in range(i+1):
            R[i][j]=R[j][i]=sum(x*y for x,y in zip(a,Z[j]))
    return R

def run():
    # Strictly positive gap to all other time-axis strings on 0 < r <= 1/3.
    a=Q(1,2)
    end=Q(1,3)
    assert (1-a*a+end**2)/(2*end)>Q(5,4)   # q_U<1/2
    assert (1-2*end**2)/(2*end**2)>Q(17,8) # q_C<1/4
    assert 2*Q(1,2)**3+Q(1,2)**3==Q(3,8)
    assert end/(1-a*a)+end/(1+a*a)+end==Q(47,45)
    K=84
    scale=10**22
    lo=Q(31741932687,10**11)
    hi=Q(31741932688,10**11)
    assert Q(1,4)<lo<hi<end
    def errors(r):
        # 2*U^* P_parity U loses only a squared Hilbert-Schmidt tail.
        # For H use 1/(1-4r^2) >= 1/sqrt(1-4r^2).
        u=2*r*(a+r)**(2*(K+1))/(1-(a+r)**2)
        c=r*(2*r)**(K+1)/(1-4*r*r)
        return u+c+Q(K+1,scale)
    budget=Q(1,10**14)
    assert errors(lo)<budget and errors(hi)<budget
    # A trace of a high even power dominates the spectral norm to that power.
    target=scale*(1-budget-Q(1,10**12))
    assert target.denominator==1
    for parity in [0,1]:
        Z=finite(lo,K,scale,parity)
        Z2=square(Z)
        Z4=square(Z2)
        Z8=square(Z4)
        trace16=sum(z*z for row in Z8 for z in row)
        assert trace16 < target.numerator**16
    # Any vector will do for a lower certificate. Choose Z^5 e_0.
    Z=finite(hi,K,scale,0)
    v=[1]+[0]*K
    for _ in range(5):
        v=[sum(x*y for x,y in zip(row,v)) for row in Z]
    value=sum(x*sum(y*z for y,z in zip(row,v)) for row,x in zip(Z,v))
    norm2=sum(x*x for x in v)
    assert norm2>0
    assert Q(value,scale*norm2)>1+budget+Q(1,10**12)
    return {"centres":["-1/2","+1/2"],"massless_d":3,
            "strict_lower_radius":str(lo),"strict_upper_radius":str(hi),"width":str(hi-lo),
            "degree_cutoff":K,"rounding_scale":str(scale),
            "tail_and_roundoff_below":str(budget),"test_margin_above":"1/1000000000000",
            "lower_endpoint_proof":"both integer 16th traces",
            "upper_endpoint_proof":"integer Rayleigh vector",
            "off_axis_norm_ceiling":"3/8","primary_witness_at_r=1/3":"47/45"}


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
