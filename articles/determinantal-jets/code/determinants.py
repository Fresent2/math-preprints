"""Two computations for the determinant fibres. Rational row ranks and
constant terms of Laurent polynomials by the Jacobi triple product."""
from demazure import *
import sys
from rank_three import compositions
from itertools import combinations_with_replacement
from time import perf_counter

def pluswt(x,y):return tuple(a+b for a,b in zip(x,y))
def minuswt(x,y):return tuple(a-b for a,b in zip(x,y))
def scalar(w,n):return tuple(a*n for a in w)
def root(m,a,b):return tuple(int(i==a)-int(i==b) for i in range(m))
def wt(m,v):
    x=[0]*m
    for i,a,b in v:
        if a<m:x[a]+=1;x[b]-=1
    return tuple(x)

@cache
def block(M,kind,i,a,b):
    # Ordinary matrix, last singleton, or fixed matrix S plus -S(-x).
    m=M if kind=='main' else M-1 if kind=='line' else M//2
    if (a<m)!=(b<m):return {}
    if a<m or kind=='line':return letter(i,a,b)
    return scaled(letter(i,a-m,b-m),(-1)**(i+1))

@cache
def ext(M,kind,R,C,v):
    n=len(R)
    return total(minor(range(n),range(n),
           lambda z,i,j:block(M,kind,d[i],R[i],C[j]))
           for d in compositions(n,v))

@cache
def eqs(M,kind,D):
    m=M if kind=='main' else M-1 if kind=='line' else M//2
    x=lambda v,i,j:block(M,kind,v,i,j)
    I=range(M);r=M//2
    out=[]
    def save(g,label):
        if not g:return
        a=next(iter(g));d=len(a);e=sum(j[0] for j in a);w=wt(m,a)
        check(all(wt(m,u)==w and len(u)==d and sum(v[0] for v in u)==e for u in g))
        if max(w,default=0)>D:return
        out.append((d,e,w,g,label))
    save(total(x(0,i,i) for i in I),'trace')
    for v in range(D-1):
        for a,b in product(I,repeat=2):
            g=total(scaled(times([x(v-j,a,s),x(j,s,b)]),(-1)**j)
                    for s in I for j in range(v+1))
            save(g,'product')
        if v%2:
            g=total(scaled(times([x(v-j,a,b),x(j,b,a)]),(-1)**j*(v-j))
                    for a,b in product(I,repeat=2) for j in range(v))
            save(g,'derivative')
    for k in (r+1,r):
        if k==r and M%2:continue
        for R,C in product(combinations(I,k),repeat=2):
            for v in range(D+1-k):
                g=ext(M,kind,R,C,v)
                if k==r:
                    Rc,Cc=(tuple(i for i in I if i not in J) for J in (R,C))
                    h=ext(M,kind,Cc,Rc,v)
                    g=total([g,scaled(h,-(-1)**(k+v+sum(R)+sum(C)))])
                save(g,'rank' if k>r else 'middle')
    return out

@cache
def columns(m,kind,d,e,w):
    if kind!='line':return words(m,d,e,w)
    return tuple(v+tuple((t,m,m) for t in s)
                 for n in range(d+1) for j in range(e+1)
                 for s in combinations_with_replacement(range(j+1),n) if sum(s)==j
                 for v in words(m,d-n,e-j,w))

def rank(M,kind,d,e,w):
    m=len(w)
    V=columns(m,kind,d,e,w)
    Q=Quotient(1,0,0,(0,))
    Q.col={x:i for i,x in enumerate(V)}
    def rows(only):
        for c,t,b,g,label in eqs(M,kind,d+e):
            if c>d or t>e or (label=='product')!=only:continue
            for v in columns(m,kind,d-c,e-t,minuswt(w,b)):
                yield {tuple(sorted(v+u,key=lambda a:(a[1]==m,a))):s for u,s in g.items()}
    first=Q.add(rows(True))
    extra=Q.add(rows(False))
    if kind=='pair':check(extra==0)
    return [len(V),first,extra,len(V)-first-extra,digest(Q.pivs)]

def target(m,kind,D):
    z=(0,)*m
    P=[Counter() for d in range(D+1)]
    P[0][z]=1
    for d in range(1,D+1,2):
        for i,j in product(range(m),repeat=2):
            if kind=='main' and i==j==m-1:continue
            w=root(m,i,j)
            for b in range(d,D+1):
                for k,n in P[b-d].items():P[b][pluswt(k,w)]+=n
    return P

def raw(m,kind,D):
    M=m if kind=='main' else m+1 if kind=='line' else 2*m
    Y=target(m,kind,D)
    z=(0,)*m
    out=[]
    for N in range(1,D+1):
        W=set()
        # No weight of mode N has positive part larger than N.
        for s in range(0,N+1):
            for a in parts(s,s):
                for b in parts(s,s):
                    if len(a)+len(b)>m:continue
                    W.add(a+(0,)*(m-len(a)-len(b))+tuple(-i for i in b[::-1]))
        for w in sorted(W):
            if N>5 and w!=z:continue
            vals=[rank(M,kind,d,N-d,w) for d in range(1,N+1) if sum(abs(y) for y in w)<=2*d]
            value=sum(t[-2] for t in vals)
            if kind!='pair':check(value==Y[N][w],(m,kind,N,w,value,Y[N][w]))
            out.append([N,w,value,vals])
        words.cache_clear();columns.cache_clear()
    eqs.cache_clear();ext.cache_clear()
    return dict(m=m,kind=kind,max_mode=D,all_weights_through=min(5,D),ranks=out)


def density(m,D):
    # Suppress a common Euler series from the triple product.
    Y={((0,)*m,0):1}
    for i,j in combinations(range(m),2):
        a=root(m,i,j)
        T={}
        for b in range(-D-1,D+2):
            r=b*(b-1)
            if r>D:continue
            for l in (0,1):
                c=scalar(a,b-l)
                for (w,k),u in Y.items():
                    if k+r<=D:update(T,(pluswt(w,c),k+r),u*(-1)**((b+l)%2))
        Y=T
    Q={}
    for (w,k),v in Y.items():
        # Collapse by symmetry before evaluating the branching rule.
        v0=tuple(sorted(w,reverse=True))
        if v0 not in Q:Q[v0]=[0]*(D+1)
        Q[v0][k]+=v
    return {w:tuple(t) for w,t in Q.items()}

def fac(t,n,D):
    y=[1]+[0]*D
    for i in range(t,t*n+1,t):
        for j in range(D,i-1,-1):y[j]-=y[j-i]
    return tuple(y)

def check_constant(m,D,H):
    Q=density(m,D)
    z=(0,)*m
    cases=[]
    for s in range(H+1):
        for a in parts(s,s):
            for b in parts(s,s):
                if len(a)+len(b)>m:continue
                lam=a+(0,)*(m-len(a)-len(b))+tuple(-i for i in b[::-1])
                L=[0]*(D+1)
                for w,p in Q.items():
                    if sum(t for t in w if t>0)>s:continue
                    C=convolve(p,local(lam,D,w),D)
                    L=[l+c for l,c in zip(L,C)]
                if a==b:
                    lhs=L
                    for i,v in enumerate(a):
                        u=a[i+1] if i+1<len(a) else 0
                        lhs=convolve(lhs,fac(2 if 2*(i+1)==m else 1,v-u,D),D)
                    rhs=([0]*s+list(Q[z]))[:D+1]
                    for i,j in zip(lam,lam[1:]):rhs=convolve(rhs,fac(1,i-j,D),D)
                    check(list(lhs)==list(rhs),(m,lam,lhs,rhs))
                else:check(not any(L),(m,lam,L))
                cases.append([lam,L])
    local.cache_clear()
    return dict(m=m,through=D,positive_part=H,raw_denominator=Q[z],raw_numerators=cases)

def run(quick=False):
    cases=[]
    for m,d in [(2,5 if quick else 9),(3,4 if quick else 8),(4,3 if quick else 7)]:
        for kind in ('main','line','pair'):
            start=perf_counter()
            n=min(d,6) if kind=='pair' else d
            b=raw(m,kind,n)
            cases.append(b)
            print('ranks',kind,m,n,len(b['ranks']),round(perf_counter()-start,2),flush=True)
    scal=[check_constant(m,6 if quick else 11,3 if quick else 6) for m in (2,3,4)]
    return dict(field='Q',coefficient_cases=cases,constant_terms=scal)

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'determinants.json').write_text(
              json.dumps(A,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

