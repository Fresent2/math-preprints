"""Wick-residue certificate, over the rationals. No matrix sampling."""
from functools import lru_cache
from itertools import combinations, product, permutations
from math import factorial
from collections import defaultdict,Counter
import sympy as s
H=s.Symbol('H')
def add(A,B,c=1):
    for u,v in B.items(): A[u]=A.get(u,0)+c*v
    return A
def plus(*seq):
    d={}
    for a in seq:add(d,a)
    return {w:s.expand(x) for w,x in d.items() if s.expand(x)!=0}
def scale(a,c):return {w:x*c for w,x in a.items()}
@lru_cache(None)
def dx(w):
    d=Counter()
    for i,u in enumerate(w):
        for j,b in enumerate(u):
            t=list(w);v=list(u);v[j]+=1;t[i]=tuple(sorted(v));d[tuple(t)]+=1
    return d
def diff(a,n=1):
    for _ in range(n):
        b={}
        for w,x in a.items():add(b,dx(w),x)
        a=b
    return a
def pair(p,q):
    return (tuple(sorted(p)),tuple(sorted(q)))
def mon(p,q):
    return {pair(p,q):1}
def multiply(u,v):return pair(u[0]+v[0],u[1]+v[1])
@lru_cache(None)
def matches(A,B):
    out=[]
    for k in range(min(len(A),len(B))+1):
        for i in combinations(range(len(A)),k):
            for j in permutations(range(len(B)),k):
                out.append((tuple(a for t,a in enumerate(A) if t not in i),
                            tuple(b for t,b in enumerate(B) if t not in j),
                            tuple((A[p],B[q]) for p,q in zip(i,j))))
    return out
@lru_cache(None)
def wick(C):
    # Laurent coefficients of derivatives of e^y/(e^y-1)^2.
    if not C:return {0:s.S(1)}
    q=C[-1]; a,b=q;m=a+b
    z={-m-2:s.S((-1)**a*factorial(m+1))}
    for j in range(m,12,1):
        if j%2==0:
            z[j-m]=(-1)**(b+1)*s.bernoulli(j+2)/((j+2)*factorial(j-m))
    out=defaultdict(lambda:s.S(0))
    for i,v in wick(C[:-1]).items():
        for j,u in z.items():out[i+j]+=v*u
    return dict(out)
@lru_cache(None)
def op(u,v,order=0):
    out={}
    for (a,d,c),(b,e,g) in product(matches(u[0],v[1]),matches(u[1],v[0])):
        if not (c or g):continue
        p=pair(a,b);q=pair(e,d)
        for l,z in wick(c+g).items():
            k=-1-l-order
            if k<0:continue
            for w,x in diff({p:1},k).items():
                t=multiply(w,q)
                out[t]=out.get(t,0)+x*z/factorial(k)
    return {w:x for w,x in out.items() if x}
def br(A,B,order=0):
    out={}
    for u,x in A.items():
        for v,y in B.items():
            add(out,op(u,v,order),x*y)
    return plus(out)
def units(p,q):
    for i in range(q+1):
        if p==0:
            if i==0:yield ()
        else: yield from seqs(p,i)
@lru_cache(None)
def seqs(p,m,lo=0):
    if p==0:return ((),) if m==0 else ()
    return tuple((j,)+v for j in range(lo,m//p+1) for v in seqs(p-1,m-j,j))
def cols(wt):
    for p in range(1,1+wt//2):
        for d in range(wt-2*p,-1,-2):
            for i in range(d+1):
                for x,y in product(seqs(p,i),seqs(p,d-i)):yield x,y
def quot(A):
    # modulo total derivatives, lower the unique largest strictly positive X derivative
    out={}
    for w,x in A.items():add(out,quotw(w),x)
    return plus(out)
@lru_cache(None)
def quotw(w):
    x,y=w
    if not x or not x[-1] or len(x)>1 and x[-1]==x[-2]:return {w:s.S(1)}
    p=(x[:-1]+(x[-1]-1,),y)
    q=dict(dx(p));d=q.pop(w)
    out={}
    for v,m in q.items():add(out,quotw(v),s.Rational(-m,d))
    return out
def single(a=0,b=0):
    return mon((a,),(b,))
T=single()
S=single(1)
C=single(2)
U=mon((0,0),(0,0))
D=plus(scale(S,-H),scale(T,s.Rational(1,3)),scale(C,-s.Rational(4,3)),scale(U,-1))
M=plus(scale(T,3*H),single(0,1),scale(single(1),-1))
def G(A):
    return plus(scale(diff(A),3*H**2),scale(diff(A,3),-3),scale(br(D,A),-2))
def symbolsFor(wt,name,maxh,integral=False):
    result={}
    for k in range(maxh,-1,-1):
        for i,(a,b) in enumerate(cols(wt-k)):
            if integral and (a,b) not in quotw((a,b)):continue
            if not integral and a>b:continue
            if not integral and a==b and k%2==0:continue
            c=s.Symbol(name+str(k)+'_'+str(i))
            add(result,{(a,b):c*H**k})
            if not integral and a<b:add(result,{(b,a):(-1)**(k+1)*c*H**k})
    return result
def coeff(A):
    return dict((w,s.Poly(v,H)) for w,v in A.items())
def system(A):return [c for v in coeff(A).values() for c in v.all_coeffs() if c!=0]
def var(A):
    return {k for v in A.values() for k in s.sympify(v).free_symbols if k!=H}
def lin():
    # G5 = H^4 d + t H^2 d^3 + u d^5 - ad_L, no H^3 S in L.
    L=symbolsFor(6,'l',2,True)
    N=symbolsFor(5,'n',3,False)
    t,u=s.symbols('t u')
    r=quot(br(D,L))
    z=plus(scale(diff(M),H**4),scale(diff(M,3),t*H**2),scale(diff(M,5),u),scale(br(L,M),-1),scale(G(N),-1))
    V=sorted(var(L)|var(N)|{t,u},key=str)
    eq=system(r)+system(z)
    print('unknowns',len(V),'equations',len(eq),flush=True)
    mat,b=s.linear_eq_to_matrix(eq,V)
    l=s.linsolve((mat,b),V)
    if not l:print('no solution');return
    sol=dict(zip(V,next(iter(l))))
    print('t,u',sol[t],sol[u])
    for name,a in [('L',L),('N',N)]:
        print(name)
        for w,v in a.items():
            y=s.factor(v.subs(sol))
            if y:print(w,y)
    print('Rank',mat.rank())
if __name__=='__main__':lin()

