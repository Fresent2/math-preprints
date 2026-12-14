"""Exact checks of the scalar twist estimates with two independent smearings.

No floating point arithmetic is used. The symbolic test is an identity in three
indeterminates. The other tests have the finite ranges specified in run().
The tests do not certify analytic continuation or any infinite exchange.
"""
from fractions import Fraction as F
from math import comb, factorial
from functools import lru_cache
import sympy as sy

@lru_cache(None)
def rise(a, m):
    v=F(1)
    for j in range(m):
        v *= a+j
    return v

@lru_cache(None)
def gh(a):
    """Gamma(a), with a possible factor sqrt(pi) stripped."""
    a=F(a)
    if a.denominator==1:
        return F(factorial(int(a)-1))
    assert a.denominator==2 and a>0
    return rise(F(1,2),int(a))

def column(L,k,n):
    """Closed coefficient from a Jacobi projection, integral L."""
    v=[]
    for i in range(k+1):
        l=L+2*(k-i)
        j=n-k+i
        if not 0<=j<=i:
            v.append(F(0))
            continue
        c=2**l*gh(l+j+F(1,2))/gh(l+j+1)
        beta=gh(l+i+1)*gh(j+F(1,2))/gh(l+i+j+F(3,2))
        v.append(c*comb(i,j)*beta/(2*4**(l+i)))
    return v

@lru_cache(None)
def P(m):
    """Legendre coefficients in ordinary powers by the three-term recurrence."""
    if m<2:
        return (F(1),) if m==0 else (F(0),F(1))
    a=(F(0),)+P(m-1)
    b=P(m-2)+(F(0),F(0))
    return tuple(((2*m-1)*x-(m-1)*y)/m for x,y in zip(a,b))

def from_angular_contour(L,k,n):
    """Coefficient of u^(L+2*(k-i)) in P_{L+2n}(u*b*(1-b)+1/u).
    Integrate in b over [0,1] after multiplying by (b*(1-b))^i.
    """
    poly=P(L+2*n)
    out=[]
    for i in range(k+1):
        target=L+2*(k-i)
        total=F(0)
        for j in range(target,len(poly),2):
            a=(j+target)//2
            total+=poly[j]*comb(j,a)*F(factorial(a+i)**2,factorial(2*(a+i)+1))
        out.append(total)
    return out

def R(L,vec):
    k=len(vec)-1
    M=L+2*k-1
    last=F(0)
    out=[]
    for i in range(k):
        last=(2*((2*M-2*i+1)*vec[i+1]-(2*i+1)*vec[i])+i*last)/(M-i)
        out.append(last)
    return out

def symbol():
    """Divide the three nonzero entries by entry i+1 of the input column."""
    M,a,i=sy.symbols("M a i")
    X=M-i
    t=X+1-a
    z=i+1-a
    half=sy.S.Half
    y=z/(i+1)*(t-half)/t*(X+1)/(z-half)
    zu=4*a/(i+1)*(M+3*half-a)/X
    zv=4*a*z/(i+1)*(t-half)/t*(M+3*half-a)/(z-half) # includes i
    assert sy.factor(X*zu-zv-2*((2*X+1)-(2*i+1)*y))==0

@lru_cache(None)
def T(L,k,delta,B):
    """Laplace transform of a normalized negative integer power.
    At B-delta=-n-1 the distribution is the nth delta derivative times
    (1+v)^(-B). Evaluate derivatives of exp(-r) times a polynomial and
    integrate their squares exactly. No differential equation is used.
    """
    p=L+2*k+1-delta
    n=delta-B-1
    assert p>=0 and n>=0
    c=[comb(n,i)*rise(B,n-i)/2**(B+n-i) for i in range(n+1)]
    out=[]
    for _ in range(k+1):
        out.append(sum(x*y*rise(p+1,i+j)/2**(p+1+i+j)
                       for i,x in enumerate(c) for j,y in enumerate(c)))
        c=[(i+1)*x-y for i,(x,y) in enumerate(zip(c[1:]+[F(0)],c))]
    return tuple(out)

def vecadd(v,w,a):
    return [x+a*y for x,y in zip(v,w)]

def gff(L,k,J,delta):
    """Both sides of the full leading contour formula, divided by pi^2."""
    def term(n):
        spin=J+2*n
        B=delta+spin
        ope=2*rise(delta,spin)**2/(factorial(spin)*rise(2*delta+spin-1,spin))
        return 4**delta*ope*F(factorial(2*B-1),factorial(B-1)**2)
    y=[F(0)]*(k+1)
    for n in range(k+1):
        y=vecadd(y,column(L,k,n),term(n))
    x=[v*F(2**(delta+1)*4**delta,factorial(delta-1)**2)
       for v in T(L,k,delta,0)]
    assert y==x,(L,k,J,delta,x,y)

def run():
    symbol()
    nc=nr=nt=ng=nb=ne=0
    for L in range(2,10):
        for k in range(0,10):
            for n in range(k+4):
                w=column(L,k,n)
                assert w==from_angular_contour(L,k,n)
                nc+=1
                if k:
                    assert R(L,w)==column(L,k-1,n)
                    nr+=1
            if k>0:
                delta=L+2*k-1
                for B in range(delta):
                    assert tuple(R(L,T(L,k,delta,B)))==T(L,k-1,delta,B)
                    nt+=1
                for nu in (1,2,3):
                    d=L+2*k+1
                    for B in range(nu,d):
                        sums=[F(0)]*(k+1)
                        for a in range(d-B):
                            z=rise(nu,a)*rise(1+B-d,a)**2/factorial(a)
                            sums=vecadd(sums,T(L,k,d,B+a),z)
                        assert sums==[x/2**nu for x in T(L,k,d-nu,B-nu)]
                        nb+=1
                if k==1:
                    delta=L+2
                    for B in range(delta):
                        v=R(L,T(L,1,delta,B))[0]
                        assert (v==0) if B==0 else (v>0)
                        ne+=1
    for J in range(2,12,2):
        for delta in range(1,9):
            for k in range(6):
                gff(J+delta-1,k,J,delta)
                ng+=1
    return dict(symbolic_recurrence=True,legendre_projections=nc,
                angular_recurrences=nr,transform_recurrences=nt,
                transverse_sums=nb,edge_tests=ne,gff_normalizations=ng)

if __name__=="__main__":
    print(run())

