"""Rational polynomial verification of the compensating triangular test at an opposite pair.
The two contractions are evaluated on four diagonal slots before specialization.
Interpolation is univariate twice; it never divides by a specialized zero.
"""
from itertools import combinations,product
from fractions import Fraction as F
from math import prod
from pathlib import Path
from coefficients import check,digest
import json

def plus(A,x):
    return prod(x+i for i in A)

def vand(A):
    return prod(x+y for x,y in combinations(A,2))

def divided(T,l,h):
    # quotient in descending powers; evaluate the quotient of p_T(t) by (t+l)(t-h) at -h
    c=[1]
    for i in T:
        c=[a+i*b for a,b in zip(c+[0],[0]+c)]
    u=0
    for i in range(len(T)-1):
        q=c[i]
        u=(-h)*u+q
        c[i+1]-=q*(l-h)
        c[i+2]+=q*l*h
    return u

def active(I,T,power):
    i,j=I
    return i*j*sum(F(plus(T,l)*divided(T,l,h)*l**(2*power),l-h) for l,h in ((i,j),(j,i)))

def original(A,D,U,power=0):
    # Common Vandermonde V_+(A)V_+(D) stripped from test 1 minus twice test 2.
    s=(-1)**(len(D)*(len(D)+1)//2)
    f=F(0)
    for pairs in combinations(range(len(A)),2):
        I=tuple(A[i] for i in pairs)
        B=tuple(a for i,a in enumerate(A) if i not in pairs)
        f+=F(s*prod(b-d for b in B for d in D)*prod(plus(U,i) for i in I),
             prod(i-b for i in I for b in B))*active(I,B+D+U,power)
    if len(A)==3 and len(D)==1:
        f-=2*sum(A)*D[0]**(2*power+1)*prod(plus(U,i) for i in A+D)
    return f

def functional(A,D,U,power=0):
    return original(A,D,U,power)*vand(A)*vand(D)
def once(A,D,U,y,power=0):
    # derivative of the factor (y1+y2) at y1=-y2=y
    return vand(A)*vand(D)*sum(
        original(A+(y,-y)*i,D+(y,-y)*(1-i),U,power)*
        prod(x*x-y*y for x in (A if i else D)) for i in (0,1))

def twice(U,y,z,power=0):
    return sum(original((y,-y)*i+(z,-z)*j,(y,-y)*(1-i)+(z,-z)*(1-j),U,power)*
               ((y*y-z*z)**2 if i==j else 1) for i,j in product((0,1),repeat=2))
def specialize(values,target):
    f=F(0)
    for i,x in values.items():
        if target==i:return x
        f+=x*prod(F(target-j,i-j) for j in values if j!=i)
    return f

def test(n,x,y,power):
    U=tuple(range(11,11+n-2))
    if U:
        u=U[:-1];z=U[-1]
        for d in range(4):
            v=(1,2,3)
            A=v[:d];D=v[d:]
            t1=functional(A+(z,),D,u+(-z,),power)
            t2=functional(A,D+(-z,),u+(z,),power)
            check(not t1+t2,('mixed',n,x,y,d))
    check(not twice(U,y,y+2,power),('double',n,power))
    for i in (0,1):
        A=(x,)*i;D=(x,)*(1-i)
        check(not once(A+(0,),D,U,y,power)+once(A,D+(0,),U,y,power),('theta',n,x,y))
    check(not once((x,),(x,),U,y,power),('det',n,x,y))
    def T(w,s):
        return once((x,w),(),U,s,power)+once((),(x,w),U,s,power)
    # Original degree is 4n-3+2*power. Use more interpolation points than necessary.
    N=4*n+2*power+1
    def contact(s):
        tab={w:T(w,s) for w in range(40,40+N)}
        check(not specialize(tab,-x),('single0',n,s))
        t={w:f/(w+x) for w,f in tab.items()}
        check(not specialize(t,-x),('single1',n,s))
        h={w:f/(w+x) for w,f in t.items()}
        return specialize(h,-x)
    # For n=2 we also check the full evaluation in y before putting y=x.
    tab={s:contact(s) for s in range(200,200+N)}
    z=specialize(tab,x)
    goal=2*x**(2+2*power)*prod((b*b-x*x)**2 for b in U)
    check(z==goal and z,(n,x,y,z,goal))
    return dict(n=n,x=x,power=power,upper=U,double_contraction=int(z),grid=N,grid_sha256=digest([(s,str(a)) for s,a in tab.items()]))
def run(quick=False):
    rows=[test(n,3,7,p) for n in range(2,5 if quick else 9) for p in ((0,) if quick else (0,1,2))]
    return dict(field='Q',tests=rows)

if __name__=='__main__':
    import sys
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'contact.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')
