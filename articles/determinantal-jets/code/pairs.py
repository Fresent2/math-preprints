"""Independent rank calculations and exact summation for the two by two blocks.
All modes refer to the homogeneous pieces of the full coefficient ideal.
"""
from coefficients import *
from itertools import combinations_with_replacement
from pathlib import Path
from math import comb
from time import perf_counter
import sys

def summation():
    import sympy as sp
    u,v,w,q,x=sp.symbols('u v w q x')
    s=u*v
    T=x*u**2*v
    d0,d1,d2,d3=(1+q**i*T for i in range(4))
    A=1-T**2*w;B=1-q**2*T**2*w
    P=d2*d3
    N=d0*d1+q*s*(1+q*T*w)*A+q**2*s**2*w*A*B
    L=(1-x)*N*P-A*B*N.subs(x,q**2*x)
    V=u*x*(d1+T*w)
    W=u*T*(x*(1+q*s*x)*P-q**4*v*A)
    R=x*(q**2*s*(T+s)*w*A+(1+s)*d1+T+q*s+w*T*(s+q*T))
    J=q*x*u*T**2*w
    def shift(K,i,j,k):
        return K.subs({u:q**i*u,v:q**(2*j)*v,w:q**(2*k)*w})
    X=[L,
       -q**3*s**2*(1-w)*A*shift(V,0,1,-1)+(1-v)*P*V,
       -q**3*s**2*w**2*A*shift(W,0,0,1)+(1-w)*W,
       -q**3*u*s**2*w*A*B*shift(R,1,0,0)+(1-u)*P*R,
       -q**6*s**4*w**2*A*B*shift(J,0,1,0)+(1-v)*P*J]
    def data(Y):
        return [[list(t),int(v0)] for t,v0 in sp.Poly(Y,q,x,u,v,w,domain='ZZ').terms() if v0]
    T=[data(Y) for Y in X]
    check(not data(sum(X)))
    return dict(support=[len(z) for z in T],digest=digest(T))

@cache
def splits(n,t,h=0):
    if not n:return ((),) if not t else ()
    return tuple((i,)+a for i in range(h,t//n+1) for a in splits(n-1,t-i,i))

@cache
def D(i):
    return total(scaled(times([letter(j,0,k),letter(i-j,1,1-k)]),(-1)**k)
                 for j in range(i+1) for k in (0,1))

def candidates(n,H,a,r,e):
    for d in range(e-r+1):
        for C in splits(n,d):
            for b in range((e-r-d)//2+1):
                for Y in splits(r,b):
                    for E in splits(H,e-r-d-2*b):
                        yield times([letter(i,0,1) for i in C]+[theta(2)]*a+
                                    [eta(2,i) for i in Y]+[D(i) for i in E])

def denominator(n,H,a,r,limit):
    z=[0]*(limit+1)
    for b in range(r//2+1):
        c=r-2*b
        base=n+3*H*(H+1)//2+(2*H+1)*(2*b+c)+4*b*b+4*b*c+2*c*c
        base+=(H+1+2*b)*a+2*c*int(a==2)+n*(2*H+2*b+a)
        for d in range(min(int(a==1),n)+1):
            for j in range((n-d)//2+1):
                l=n-d-2*j
                g=base+2*c*(j+d)+comb(l,2)+(int(a==1)-d)*n
                if g>limit:continue
                T=[0]*(limit+1);T[g]=1
                for p,t in [(1,H),(2,b),(2,c),(2,j),(1,l)]:
                    for i in range(1,t+1):
                        for k in range(g+p*i,limit+1):T[k]+=T[k-p*i]
                z=[x+y for x,y in zip(z,T)]
    return z

def blocks(n,d):
    for H in range((d-n)//2+1):
        e=d-n-2*H
        for r in range(e//2,-1,-1):
            a=e-2*r
            if a<=2:yield H,a,r

def ranks(M):
    rows=[];total=0
    for n in range(M+1):
        start=perf_counter()
        for d in range(max(n,1),M+1):
            pred={(H,a,r):denominator(n,H,a,r,M) for H,a,r in blocks(n,d)}
            for e in range(M-d+1):
                if not any(e>=r and (n or H or (r and (e-r)%2==0) or e==r==0) for H,a,r in pred):continue
                R=Quotient(2,d,e,(n,-n))
                dims=[]
                for (H,a,r),F in pred.items():
                    P=list(candidates(n,H,a,r,e))
                    h=R.add(P)
                    check(h==F[d+e],(n,d,e,H,a,r,h,F[d+e]))
                    total+=1
                    dims.append([H,a,r,len(P),h])
                A=R.summary()
                rows.append([n,d,e,A['columns'],A['blocks'][0],dims,A['rational_pivots_sha256']])
                R.clear()
        print('size two',n,len(rows),total,round(perf_counter()-start,2),flush=True)
    return dict(max_mode=M,entries=total,columns='n,d,e,words,[relations,rank],[[H,a,r,products,rank_increment]],sha',rows=rows)

def modes(N,M):
    E=[1]+[0]*M
    for j in range(1,M+1):
        for i in range(M,j-1,-1):E[i]+=E[i-j]
    out=[]
    for n in range(N+1):
        if n:
            for i in range(2*n,M+1):E[i]+=E[i-2*n]
        T=[0]*(M+1)
        for d in range(n,M+1):
            for H,a,r in blocks(n,d):
                y=denominator(n,H,a,r,M)
                T=[z+t for z,t in zip(T,y)]
        check(T==[0]*n+E[:M-n+1],(n,M))
        out.append((n,digest(T),T[-1]))
    return dict(max_mode=M,top=out)

def run(quick=False):
    return dict(field='Q',identity=summation(),ranks=ranks(7 if quick else 12),
                totals=modes(6,24) if quick else modes(25,90))
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'pairs.json').write_text(
              json.dumps(A,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
