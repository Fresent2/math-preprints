"""Certificates for generalized free scalar sewing. Standard-library integers only."""
from fractions import Fraction as F
from math import comb, factorial
from decimal import Decimal, localcontext

def conv(a, b):
    out=[0]*(len(a)+len(b)-1)
    for j,x in enumerate(a):
        for k,y in enumerate(b):
            out[j+k]+=x*y
    return out

def power(a,k):
    p=[1]
    for _ in range(k):
        p=conv(p,a)
    return p

def entry(i,j):
    return sum(comb(2*j,l)*3**l*comb(2*j+2*i-l,2*j) for l in range(1+min(2*i,2*j)))

def matrix(K):
    return [[entry(i,j) for j in range(K+1)] for i in range(K+1)]

def eigen_test(A,t,D,steps=50,prec=60):
    # Trial polynomial by integer power iteration on a Taylor section.
    K=len(A)-1
    R=10**prec
    p=[R]+[0]*K
    r=[t**(4*j) for j in range(K+1)]
    s=[D**(4*j) for j in range(K+1)]
    for _ in range(steps):
        a=[x*y//z for x,y,z in zip(p,r,s)]
        q=[sum(x*y for x,y in zip(row,a)) for row in A]
        p=[x*R//q[0] for x in q]
    return (4*t*q[0] > D*R),p

def bernstein_witness(p,t,D,W=16):
    # Test Lp - p on x^2 in [0,1/W], clearing all denominators.
    assert t>0 and W*t*t<=D*D and all(x>=0 for x in p) and p[0]>0
    K=len(p)-1
    z=[0]*(4*K+3)
    for j,pj in enumerate(p):
        a=conv(power([1,-3],2*j),power([1,-1],2*j+1))
        b=conv(a,power([1,0,-1],2*(K-j)))
        c=4*t*t**(4*j)*D**(4*(K-j))*pj
        for l in range(0,len(b),2):
            z[l//2]+=b[l]*c
    h=conv(p,power([1,-1],2*K+1))
    z=[z[l]-x*D**(4*K+1) for l,x in enumerate(h)]
    n=len(z)-1
    # Convert z(y) to degree n on 0<=y<=1/W. Values scaled by n! W^n.
    a=[v*W**(n-j)*factorial(j)*factorial(n-j) for j,v in enumerate(z)]
    b=[sum(a[j]*comb(i,j) for j in range(i+1)) for i in range(n+1)]
    scale=factorial(n)*W**n*D**(4*K+1)*p[0]
    return min(b),max(b),scale

def exact_decimal(a,b,places=20):
    with localcontext() as ctx:
        ctx.prec=places
        return str(Decimal(a)/Decimal(b))

def certify(K=21,places=18):
    D=10**places
    A=matrix(K)
    lo,hi=D//5,D//4
    while hi-lo>1:
        t=(hi+lo)//2
        gt,p=eigen_test(A,t,D)
        if gt: hi=t
        else: lo=t
    out=[]
    for t in (lo,hi):
        _,p=eigen_test(A,t,D)
        m,M,s=bernstein_witness(p,t,D)
        assert M<0 if t==lo else m>0, (t,exact_decimal(m,s),exact_decimal(M,s))
        L=F(D*D+3*t*t,2*D*t)
        out.append(dict(t=t,D=D,lower_L=t==hi,ratio=str(L),display=exact_decimal(L.numerator,L.denominator,25),
                        poly=p,K=K,sign='negative' if M<0 else 'positive',
                        min_scaled=exact_decimal(m,s),max_scaled=exact_decimal(M,s)))
    return out

if __name__=='__main__':
    for x in certify():
        print({k:v for k,v in x.items() if k!='poly'})

