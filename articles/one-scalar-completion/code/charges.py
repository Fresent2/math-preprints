"""Exact coefficient tests in the three-dimensional current argument."""
from fractions import Fraction as F
from math import factorial as fac, comb
from functools import lru_cache
import sympy as sp


def df(r):
    return fac(2*r)//(2**r*fac(r))


def twistor(r, s):
    # Coefficient index (k,a) is C^(r-k) D'^(s-k) X^(2k-a) Y^a.
    # First form the product by differentiating Weyl-ordered exponentials.
    m = min(r, s)
    columns = []
    for j in range(2*m+1):
        b = r+s-j
        c = F(fac(2*r)*fac(2*s)*df(b), df(r)*df(s)*2**j*fac(j)*fac(2*b))
        col = {}
        for k in range((j+1)//2, m+1):
            d = c*F(fac(b), fac(r-k)*fac(s-k)*fac(2*k-j))
            for a in range(2*k+1):
                col[k,a] = d*sum((-1)**l*comb(j,l)*comb(2*k-j,a-l)
                                 for l in range(j+1) if 0 <= a-l <= 2*k-j)
        columns.append(col)
    rows = {(k,a):[col.get((k,a),0) for col in columns]
            for k in range(m+1) for a in range(2*k+1)}
    for (k,a), vals in rows.items():
        # Check both oscillator orderings including the factor of two at k=1.
        expected = F(4**k*fac(r)*fac(s),fac(2*k)*fac(r-k)*fac(s-k))
        assert sum(vals) == (expected if a==0 else 0)
        assert sum(v*(-1)**j for j,v in enumerate(vals)) == (expected if a==2*k else 0)
    rank = sp.Matrix([v for (k,a),v in rows.items() if 0<a<2*k]).rank()
    assert rank == 2*m-1
    assert rows[0,0][0] == 1
    assert sum(rows[1,0][1::2]) == r*s
    return dict(r=r,s=s,columns=2*m+1,mixed_rank=rank,free=2,monomials=len(rows))


def jacobi(r):
    w = 2*r+1
    rows = []
    for i in range(w):
        for j in range(w-i):
            k=w-1-i-j
            row=[0]*(3*w)
            row[i]=(-1)**k
            row[w+j]=(-1)**i
            row[2*w+k]=(-1)**j
            rows.append(row)
    null=sp.Matrix(rows).nullspace()
    for v in null:
        for h in (0,w,2*w):
            if r==1:
                assert v[h]==v[h+2]==v[(h+w+1)%(3*w)]-v[(h+2*w+1)%(3*w)]
            else:
                for parity in (0,1):
                    assert len({v[h+j] for j in range(parity,w,2)})==1
    return dict(rank=r,orders=w,equations=len(rows),nullity=len(null),
                even_and_odd_constant=True)


def symbol_checks():
    # Real symmetric 3 by 3 matrix example includes nontrivial current mixing.
    X=sp.Matrix([[1,2,0],[2,-1,1],[0,1,0]])
    Y=sp.Matrix([[1,0,1],[0,2,-1],[1,-1,3]])
    A=sp.Matrix([[1,0,0],[0,0,0],[0,0,0]])
    W=sp.Matrix([[0,1,0],[1,0,0],[0,0,0]])
    def L(x,y): return (x*y+y*x)/2
    def comm(x,y): return x*y-y*x
    def Q(x): return sp.trace(x.T*x)
    assert L(X,L(Y,W))-L(Y,L(X,W)) == comm(comm(X,Y),W)/4
    assert L(A,W)==W/2 and Q(W)>0
    excess=(sp.trace(W.T*L(A,W))-Q(L(A,W)))/Q(W)
    assert excess==sp.Rational(1,4)
    # Four point cyclic constants reconstructed from three scalar projections.
    for a,b,c,d in ((X,Y,A,W),(Y,W,A,W),(W,X,Y,Y)):
        formula=L(a,b)*L(c,d)+L(a,d)*L(b,c)-L(a,c)*L(b,d)
        assert sp.trace(formula)==sp.trace(a*b*c*d)
    return dict(split_weight="1/2",primary_spin_one_excess=str(excess),
                exact_trace_relations=True)


def spinfour():
    d=F(1,2)
    a=[F(1)]
    for i in range(4):
        a.append(-a[-1]*(4-i)*(d+3-i)/((i+1)*(d+i)))
    assert a==a[::-1]
    # K on an axial null descendant of order k gives 2k(h+k-1).
    for j in range(4):
        assert (j+1)*(d+j)*a[j+1]+(4-j)*(d+3-j)*a[j]==0
    return dict(primary=[str(x) for x in a],extreme_nonzero=a[0]!=0)


def scalar_test():
    d=sp.symbols("d",positive=True)
    h=(d-2)/2
    M,I=sp.symbols("M I",real=True)
    def avg(a):
        return a*(2*(a+1)/d-1)
    raw=I*avg(2*h)+4*M*avg(h)
    L=2*(I+2*M)
    pp=8*d*(4*h)*(4*h+1-d/2)*L
    scalar=sp.factor(raw-pp/(12*d)**2)
    assert sp.simplify(scalar-8*h**2*(I-M)/(3*d))==0
    assert sp.simplify(2*(1+2*h)/d-1-2*h/d)==0
    return dict(unprojected_trace=str(sp.factor(raw)),after_subtraction=str(scalar),
                d3=str(scalar.subs(d,3)),d4=str(scalar.subs(d,4)))


def run():
    return dict(twistor=[twistor(i,j) for i in range(1,9) for j in range(1,9)],
                jacobi=[jacobi(i) for i in range(1,15)],
                mixing=symbol_checks(),J4=spinfour(),pair_norm=scalar_test())


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

