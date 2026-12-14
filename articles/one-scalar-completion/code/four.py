"""Five normal products in proposition 8. Symmetrization is automatic under the summed symmetric coefficient."""

import sympy as S
from itertools import product
from collections import Counter
from math import prod, factorial
def gram(n,d):
    M={}
    def put(k,ls,c=1):
        key=tuple(sorted(ls))
        if key not in M:M[key]=[0]*7
        M[key][k]+=c
    for a,b,c in product(range(n),repeat=3):
        for i,j in product(range(d),repeat=2):
            ia,ib,ic=[n+i*n+k for k in (a,b,c)]
            ja,jb,jc=[n+j*n+k for k in (a,b,c)]
            z=n+d*n+(i*d+j)*n+c
            zd=n+d*n+(i*d+i)*n+c
            put(0,[a,a,ib,ib,jc,jc])
            put(1,[a,b,ia,ib,jc,jc])
            put(2,[a,b,ia,jb,ic,jc])
            put(3,[a,a,ib,jb,ic,jc])
            put(4,[a,a,ib,jb,c,z],d)
            put(4,[a,a,jb,jb,c,zd],-1)
            put(5,[a,b,ia,jb,c,z],d)
            put(5,[a,b,ja,jb,c,zd],-1)

    B=[[0]*7 for _ in range(7)]
    for key,row in M.items():
        w=prod(factorial(m) for m in Counter(key).values())
        for i,u in enumerate(row):
            if u:
                for j,v in enumerate(row):
                    if v:B[i][j]+=w*u*v
    G=S.Matrix(B)
    k=S.Rational(2*d,d-2)
    G[4:6,4:6]=G[4:6,4:6]*k/d**2

    return G
T=S.Matrix([[1,0,0,0,0,0,0],[0,1,0,0,0,0,0],[0,0,1,0,0,0,0],[0,0,0,1,1,0,0],[0,0,0,0,0,1,0],[0,0,0,-1,0,0,1]])

def run():
    n=S.Symbol('N')
    out={}
    for d,c,f in [(3,248832000,5*n**3+20*n**2-4*n-32),
                  (4,3057647616,4*n**3+15*n**2-8*n-28),
                  (6,63700992000,7*n**3+25*n**2-20*n-52)]:
        A,B,C=[gram(i,d) for i in range(1,4)]
        G=n*(n-2)*(n-3)/2*A-n*(n-1)*(n-3)/2*B+n*(n-1)*(n-2)/6*C
        P=(T*G*T.T)[:5,:5].applyfunc(S.factor)
        det=S.factor(P.det(method="domain-ge"))
        assert S.expand(det-c*n**5*(n-1)**3*(n+2)**4*f)==0
        assert det.subs(n,S.Rational(11,10))<0
        if d==6:assert det.subs(n,S.Rational(3,2))<0
        out[str(d)]=dict(gram=[[str(x) for x in row]for row in P.tolist()],determinant=str(det),leading_minors_at_three_halves=[str(P[:i,:i].subs(n,S.Rational(3,2)).det())for i in range(1,6)])
    return out
