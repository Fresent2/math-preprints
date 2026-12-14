"""Radial single-state polynomial for external dimension a in d=3.

Everything is computed over rational numbers or outward-rounded Arb balls.
A jet key (d,r) denotes s^(d-r)t^r. A two-power key (p,q) initially denotes
(E+m)^p (E-m)^q. It is first changed to E^h m^(2k) and then to E^p j^q
by exact Legendre moments. Terms odd in the Fourier mode m drop out.
"""
from math import comb
from fractions import Fraction as Q
from functools import lru_cache
from flint import arb,arb_mat,fmpq,ctx

def require(t,msg):
    if not t: raise ArithmeticError(msg)
def ar(x):
    if isinstance(x,arb):return x
    if isinstance(x,int):return arb(x)
    x=Q(x);return arb(fmpq(x.numerator,x.denominator))
def ker(d,i,k):
    return sum(comb(i,r)*comb(d-i,k-r)*(-1)**(k-r) for r in range(k+1))
def jets(N):
    return [(d,2*j) for d in range(1,N+1,2) for j in range(d//2+1)]
def eu(N):
    return [(d-2*j,j) for d in range(N+1) for j in range(d//2+1)]
def bi(N):
    return [(d-j,j) for d in range(N+1) for j in range(d+1)]
def one(alpha,N):
    """[x^n X^k] (1+x)^(-alpha) (rho((1+x)/2)/rho_*)^(X/2)."""
    rt=ar(2).sqrt()/2
    tab=[[ar(1)]+[ar(0)]*N]
    for n in range(1,N+1):
        row=[]
        for m in range(N+1):
            f=rt*sum((tab[n-1-i][m-1]*comb(2*i,i)/4**i for i in range(n)),ar(0)) if m else ar(0)
            row.append((f-(alpha+n-1)*tab[-1][m])/n)
        tab.append(row)
    return tab
@lru_cache(None)
def moments(N):
    # moment of order 2j as a polynomial in angular momentum l
    J=N//2
    # P_l(1+2v) = sum_{h<=l} product_{i<h}(l(l+1)-i(i+1))/(h!)^2 v^h
    # v=(cosh(t)-1)/2
    from math import factorial
    v=[0]+[Q(1,2*factorial(2*i))for i in range(1,J+1)]
    H=[Q(1)]+[Q(0)]*J
    y=[Q(1)]
    out=[[Q(0)]*(N+1) for i in range(J+1)]
    for h in range(J+1):
        for k in range(J+1):
            for j,x in enumerate(y):out[k][j]+=x*H[k]*factorial(2*k)
        H=[sum(H[i]*v[j-i] for i in range(j+1))for j in range(J+1)]
        z=[Q(0)]*(len(y)+2)
        for j,x in enumerate(y):
            z[j]-=x*h*(h+1);z[j+1]+=x;z[j+2]+=x
        y=[x/(h+1)**2 for x in z]
    return out
def transforms(N):
    """Linear maps on polynomial coefficient columns, independent of a."""
    rows=bi(N);col=eu(N)
    z=arb_mat([[ar(ker(h+j,h,2*k)) if h+j==p+2*k else ar(0) for h,j in rows] for p,k in col])
    q=moments(N)
    y=arb_mat([[ar(q[k][j]) if h==p else ar(0)for p,k in col]for h,j in rows])
    return y*z
def raw(a,N):
    """Columns for each tested derivative before the angular transform."""
    c=one(a,N)
    xy=bi(N)
    p=arb_mat([[c[i][h]*c[j][k]for i,j in xy]for h,k in xy])
    h=arb_mat([[ar(ker(d,i,r)) if i+j==d else ar(0) for d,r in jets(N)] for i,j in xy])
    return p*h
def tail(N,J):
    # E=1+J+X+Y, l=J+X
    e=bi(N)
    # E^p l^q = sum_h binom(p,h) Y^h (l+1)^(p-h) l^q
    def value(y,x,p,q):
        if y>p or x>p+q-y:return 0
        return comb(p,y)*sum(comb(p-y,i)*(J+1)**(p-y-i)*comb(q,x-i)*J**(q-x+i)for i in range(max(0,x-q),min(x,p-y)+1))
    return arb_mat([[ar(value(y,x,p,q))for p,q in e]for y,x in e])
def low(N,j):
    return arb_mat([[ar(j**k) if i==h else ar(0)for h,k in bi(N)]for i in range(N+1)])
def shift(N,d):
    return arb_mat([[ar(comb(j,i))*d**(j-i) if j>=i else ar(0) for j in range(N+1)]for i in range(N+1)])
def half(N,h):
    # row k gives [s^k](1+s)^N f(h s/(1+s))
    return arb_mat([[ar(comb(N-i,k-i))*h**i if k>=i else ar(0)for i in range(N+1)]for k in range(N+1)])
