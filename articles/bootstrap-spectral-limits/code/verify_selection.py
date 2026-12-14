"""Independent exact checks for Spectral limits of finite conformal bootstrap tests.

Only rational arithmetic and polynomial identities enter.  No optimization.
The infinite integer quadrants are certified by finite differences of order <= 6.
"""
import argparse
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
import json
from math import comb
from pathlib import Path
import sympy as sp


def require(value, message):
    if not value:
        raise ArithmeticError(message)


def symbolics():
    x, y, c = sp.symbols('x y C')
    a, b = (x-sp.Rational(1,2))*(y-sp.Rational(1,2)), (x+sp.Rational(1,2))*(y+sp.Rational(1,2))
    r, s = y*y-sp.Rational(1,4), x*x-sp.Rational(1,4)
    quartic = a*a+b*b+a*a*b*b+c*(a*b+a*a*b+a*b*b)
    def bracket(j, k):  # indices T+2j and T+2k, common f_(T+4) removed
        return x*r**(2-j)*s**(2-k)-y*s**(2-j)*r**(2-k)
    det = (bracket(0,0)+(2+c)*bracket(1,1)+bracket(2,1)
           -bracket(1,2)-2*c*bracket(0,1))
    require(sp.expand((x-y)*quartic-det)==0, 'quartic determinant')
    t, A, B, z = sp.symbols('T A B z')
    def X(j): return 4*(A-j*(j-1))/j**2
    def Y(j): return 4*(B-(j-1)*(j-2))/j**2
    lhs = 1+X(t)*Y(t)*(2+c+X(t+2)-Y(t+2))-2*c*Y(t)
    rhs = 1+X(t)*Y(t)*(2+4*(A-B-2*t-2)/(t+2)**2)+c*Y(t)*(X(t)-2)
    require(sp.cancel(lhs-rhs)==0, 'Casimir multiplier')
    k,l=sp.symbols('k l')
    poly=sp.Poly(sp.cancel(rhs.subs({A:k*(k-1),B:l*(l-1)})),k,l)
    require(poly.total_degree()==6,'degree')
    c0,c1,g=sp.symbols('c0 c1 g')
    r0=(33+24*c0)/(33+24*c1)
    require(sp.cancel((1-r0)/(r0*c1/c0-r0)-24*c0/(33+24*c0))==0,'dual fraction')
    u,v=sp.symbols('u v')
    for T in (1,3,5):
        # Divide out u^T v^(-T/2) before checking formal powers and branches.
        p=1+u**2+(u/v)**2+c*(u+u/v+u*u/v)
        require(sp.cancel(p-p.subs({u:u/v,v:1/v},simultaneous=True))==0,'pair')
        require(sp.cancel(v*v*p-u*u*p.subs({u:v,v:u},simultaneous=True))==0,'crossing')
        require(sp.cancel(p.subs({u:sp.Rational(1,4),v:sp.Rational(1,4)})-(33+24*c)/16)==0,'center')
    return {'degree':6,'determinant':True,'Casimir':True,'permutations':True,'dual_fraction':True}


def finite_differences(f, i0, j0, ni, nj):
    """All Newton coefficients of a degree-six polynomial on a shifted orthant."""
    def dif(m,i):
        return (-1)**(m-i)*comb(m,i)
    coeff = [sum(dif(m,i)*dif(n,j)*f(i0+i,j0+j)
                 for i in range(m+1) for j in range(n+1))
             for m in range(ni+1) for n in range(nj+1) if m+n<=6]
    return coeff


def quadrant(f, bad, zeros, start=3):
    """Cover Z_+^2 by a box, two strips and an orthant. Check all exceptions."""
    values = {(i,j):f(i,j) for i,j in product(range(start),repeat=2)}
    require({x for x,v in values.items() if v<0}==bad, 'negative locations')
    require({x for x,v in values.items() if not v}==zeros,'zero locations')
    rows = [finite_differences(f,i,start,0,6) for i in range(start)]
    rows += [finite_differences(f,start,i,6,0) for i in range(start)]
    rows.append(finite_differences(f,start,start,6,6))
    for row in rows:
        require(row[0]>0 and min(row)>=0,'Newton sign')
    return sum(map(len,rows)), sum(x>0 for row in rows for x in row)


def case(T):
    def XY(k,l):
        return (Q(4*(k*(k-1)-T*(T-1)),T*T),
                Q(4*(l*(l-1)-(T-1)*(T-2)),T*T))
    def r(k,l,c):
        x,y=XY(k,l)
        return 1+x*y*(2+Q(4*(k*(k-1)-l*(l-1)-2*T-2),(T+2)**2))+c*y*(x-2)
    def root(k,l):
        return r(k,l,0)/(r(k,l,0)-r(k,l,1))
    a,b=root(T,T+1),root(T+2,T+3)
    d,e=root(T,T+3),root(T+4,T+5)
    require(0<d<a<b<e,'root order')
    g=(33+24*a)/(33+24*b)
    D0,D1=g*(b-d)/(a-d),(e-a)/(e-b)/g
    d0,d1=g*b/a,1/g
    u=(1-g)/(d0-g)
    require(1<d0<D0 and 1<d1<D1,'sharp vs asymptotic ratios')
    expected={
        1:('1/16','2815/1056','1/96','121597/28080','64745/4267','4267/1518','1/23'),
        3:('9/80','135959/106400','9/224','2081/1200','16179121/2540331','282259/158270','9/119'),
        5:('25/144','62303/327712','25/352','1397087/2415504','13893569/12822675','4616163/4567486','25/223')}
    require(tuple(map(str,(a,b,d,e,d0,d1,u)))==expected[T],'printed table')
    if T==5:
        require(d0<Q(271,250) and d1<Q(271,250) and D0<Q(23,20) and D1<Q(53,50),'T=5 bounds')
    tables=[]
    for branch in (0,1):
        @lru_cache(None)
        def row(i,j):
            k,l,sgn=((T+2*i+2*j,T-1+2*i,1) if not branch else (T+2*i,T+1+2*i+2*j,-1))
            p=sgn*r(k,l,a)
            q=sgn*g*r(k,l,b)
            return (p,q,D0*p-q,D1*q-p)
        for col in range(4):
            bad=[set(),set(),{(0,0)},{(1,0)}][col] if branch else set()
            zeros=[{(0,0)},{(1,0)},{(0,1)},{(2,0)}][col] if branch else set()
            tables.append(quadrant(lambda i,j:row(i,j)[col],bad,zeros))
    # A perturbation beyond either endpoint or a reduction of either sharp
    # comparison constant must fail at a specified integer entry.
    eps=Q(1,10**12)
    require(r(T,T+1,a-eps)>0 and r(T+2,T+3,b+eps)>0,'outside cone')
    p,q,*_=row(0,1)
    require((D0-eps)*p<q,'first comparison sharp')
    p,q,*_=row(2,0)
    require((D1-eps)*q<p,'second comparison sharp')
    return {**dict(zip(('C-','C+','b','B','D-','D+','d-','d+','dual_line_mass'),
                       map(str,(a,b,d,e,D0,D1,d0,d1,u)))),
            'tables':len(tables),'Newton_coefficients':sum(i for i,j in tables),
            'positive_Newton_coefficients':sum(j for i,j in tables),
            'negative_controls':4}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--json',type=Path)
    args=parser.parse_args()
    result={'symbolic':symbolics(), **{str(t):case(t) for t in (1,3,5)}}
    report=json.dumps(result,indent=2)+'\n'
    if args.json:
        args.json.write_text(report,encoding='utf8')
    print(report,end='')
    print('PASS full quadrants, exact sharp entries and limiting constants')
