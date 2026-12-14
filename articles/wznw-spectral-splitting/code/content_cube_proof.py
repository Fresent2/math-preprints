"""All-grade content-cube identity: check the symbolic coefficient reductions,
then independently sum Pauli-allowed pair scatterings for actual partitions.
No fitting and no dependence on the Schur J implementation for the pair sum.
"""
from fractions import Fraction as F
from itertools import combinations
from neutral_schur import partitions,content,kappa,J
import sympy as S

def symbolic():
    a,b,c,L,h,B,x,y,p,q=S.symbols('a b c L h B x y p q',integer=True)
    g=lambda a,b,c: -(a-b)**2*(2*c-a-b)**2/(2*(c-a)*(c-b))
    T=lambda a,b,c:S.Rational(3,2)*(a*a+b*b+c*c-a*b-a*c-b*c)
    assert S.cancel(g(a,b,c)+g(a,c,b)+g(b,c,a)+T(a,b,c))==0
    # In the pair coefficient, the harmonic sum cancels the omitted target
    # below the lower cutoff. The polynomial remainder is evaluated here.
    Q=-h*h*(2*B+h-S.Rational(1,2))+S.summation(T(B+h,B,c),(c,0,L-1))-S.summation((x**3-2*h*h*x)/(2*h),(x,B+1,B+h))
    P=-(5*a**3-3*a*a*b-6*a*a-3*a*b*b+18*a*b+a+5*b**3-6*b*b+b)/8
    assert S.cancel(Q.subs({B:L+b,h:a-b})-P)==0
    row=lambda a:a*(a-1)*(a+1)*(5*a+2)/32
    Fa=lambda z:z*z*(z+1)**2/4
    A=S.summation(S.cancel((Fa(a)-Fa(a-y))/y),(y,1,a))
    B1=S.summation(x*(a*(a+1)-(a-x)*(a-x+1))/2,(x,1,a))
    assert S.expand((A-B1)/2-row(a))==0
    pair=S.Rational(3,8)*(p*p*q+p*q*q)-S.Rational(5,8)*(p**3+q**3)+(p+q)/16
    assert S.expand((P-S.Rational(3,2)*(a-b)**2).subs({a:p-S.Rational(1,2),b:q-S.Rational(1,2)})-pair)==0
    even=5*p**4/32-p*p/64-S.Rational(3,512)
    odd=-p**3/4+p/16
    assert S.expand(row(p-S.Rational(1,2))-even-odd)==0
    assert S.expand(row(-p-S.Rational(1,2))-even+odd)==0
    assert S.expand(pair.subs(q,p)/2-odd)==0
    print('PASS symbolic triple identity, boundary cancellation remainder, row sum and final pair/linear cancellation',flush=True)

def scatter(p):
    # Occupied integer positions x=lambda_i-i, vacuum x=-1,-2,... .
    n=sum(p);L=2*n+3
    occ={(p[i] if i<len(p) else 0)-i-1 for i in range(L)}
    # The smallest vacancy is a safe lower bound for both final particles.
    minvac=min(x for x in range(-L,n+1) if x not in occ)
    hi=max(occ);active=sorted(x for x in occ if x+hi>=2*minvac+1)
    result=F(0)
    for b,a in combinations(active,2):
        sm=a+b
        for d in range(minvac,(sm-1)//2+1):
            c=sm-d
            if c in occ or d in occ:continue
            assert (a,b)!=(c,d)
            denom=a*a+b*b-c*c-d*d
            assert denom
            result+=F((a-b)**2*(c-d)**2,denom)
    return result

def closed(p):
    C=content(p);j=sum(p)
    return F(5,8)*sum(c**3 for c in C)+F(6*j+1,8)*sum(C)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('N',type=int,default=22);parser.add_argument('--schur-through',type=int,default=9);args=parser.parse_args()
    symbolic();count=0
    for n in range(args.N+1):
        for p in partitions(n):
            v=scatter(p);assert v==closed(p),(p,v,closed(p));count+=1
            if n<=args.schur_through:
                k=kappa(p);assert v==sum(F(a*a,k-kappa(q)) for q,a in J(p).items() if kappa(q)!=k)
        print('grade',n,'partitions',len(partitions(n)),'cumulative',count,flush=True)
    print('PASS exact independent Pauli-allowed scattering sum; Schur crosscheck through',args.schur_through,flush=True)
