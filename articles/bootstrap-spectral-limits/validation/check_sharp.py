"""Exact symbolic audit of Theorem 12. No feasibility solver is used."""
from itertools import permutations
from math import comb
import sympy as s
x,R,S,k,l,t=s.symbols('x R S k l t')
def need(p):
    if not p:
        raise ArithmeticError('exact equality failed')
def part(j,h,odd):
    a=s.Poly((x-s.Rational(1,2))**j*(x+s.Rational(1,2))**h,x)
    return sum(a.nth(2*i+odd)*(R+s.Rational(1,4))**i for i in range(3))
def gamma(orb):
    return s.expand(sum(part(j,h,0)*part(j,h,0).subs(R,S)-(R+s.Rational(1,4))*part(j,h,1)*part(j,h,1).subs(R,S) for i,j,h in set(permutations(orb))))
g=[gamma(orb) for orb in [(4,0,0),(3,1,0),(2,2,0),(2,1,1)]]
need(g[1]==2*R**2*S**2-3*R**2*S-2*R**2+R*S**2+2*R*S-3*R+S)
for T in (1,3,5):
    X=lambda j:4*(k*(k-1)-j*(j-1))/j**2
    Y=lambda j:4*(l*(l-1)-(j-1)*(j-2))/j**2
    M=[s.expand(sum(a*s.prod(X(T+2*i) for i in range(2-m))*s.prod(Y(T+2*i) for i in range(2-n)) for (m,n),a in s.Poly(p,R,S).terms())) for p in g]
    need(s.expand(M[1].subs(l,T-1)-(2+X(T)))==0)
    need(s.expand(M[1].subs(k,T)-(2-3*Y(T)-2*Y(T)*Y(T+2)))==0)
    rows=[]
    for u,v in [(t,t-1),(t-1,t)]:
        ps=[s.Poly(p.subs({k:u,l:v}),t) for p in M]
        need([p.degree() for p in ps]==[8,6,5,4])
        rows.append([p.LC() for p in ps])
    need(rows[0][:2]==rows[1][:2] and rows[0][2]==-rows[1][2])
    minor=s.Matrix([[M[i].subs({k:a,l:b}) for i in (2,3,1)] for a,b in [(T,T-1),(T+2,T-1),(T,T+1)]]).det()
    need(minor!=0)
    print('T',T,'degrees 8 6 5 4','leading terms',rows,'low-label determinant',minor)
# Invert the radial K series triangularly, independent of the residue formula.
D=66
count=0
for i in range(1,D+1):
    residual=[s.Integer(j==i)for j in range(D+1)]
    for j in range(1,D+1):
        val=residual[j]/4**j
        def term(n):
            if n<0 or n%2 or n//2>j-1:return 0
            h=n//2
            return s.Rational(comb(2*h,h)*comb(2*(j-1-h),j-1-h),comb(2*j-2,j-1))
        need(val*4**j==term(j-i)-term(j-i-2))
        count+=1
        d=val*4**j
        for h in range(0,(D-j)//2+1):
            residual[j+2*h]-=d
            d*=s.Rational((2*h+1)*(j+h),(h+1)*(2*j+2*h+1))
print('PASS',count,'radial inverse coefficients, orbit polynomial, signs and separating minors')
