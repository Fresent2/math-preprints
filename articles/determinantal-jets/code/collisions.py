"""Rational test of both spaces in Collision orders in twisted matrix products.
No matrix of candidate minor ideals is used. Basis keys represent averages
of monomials over the indicated groups, with repetitions counted once.
"""
import sys,json
from math import comb,prod,lcm,gcd
from functools import cache
from pathlib import Path
from time import perf_counter
from itertools import combinations_with_replacement,combinations,product,permutations
from collections import Counter
from coefficients import update,eliminate,primitive,check,digest

@cache
def groups(h):
    return tuple(tuple(i for i,x in enumerate(h) if x==y) for y in dict.fromkeys(h))

@cache
def terms(h,w):
    if not h:return ((),) if not w else ()
    return tuple((i,)+v for i in range(w+1) for v in terms(h[1:],w-i)
                 if len(h)==1 or h[0]!=h[1] or i>=v[0])

@cache
def mon(h,r,d):
    return tuple(z+y for b in range(d//2+1)
                 for z in terms(h,d-2*b) for y in terms((1,)*r,b))

@cache
def orbit(h,z):
    return tuple(tuple(i for b in T for i in b)
           for T in product(*(sorted(set(permutations(tuple(z[i] for i in g)))) for g in groups(h))))

@cache
def traces(t,p):
    # Coalescence of p trace variables. Output multiplicities differ from
    # probabilities by the same binomial factor on every source monomial.
    return tuple(Counter((sum(t[i] for i in J),tuple(x for i,x in enumerate(t) if i not in J))
                  for J in combinations(range(len(t)),p)).items())

@cache
def local(m,h,a,p,z,k):
    n=len(h)
    if p>m or k<p+a-m:return ((('zero',z,k),1),)
    out={}
    for i,x in enumerate(h):
        u=z[i];other=z[:i]+z[i+1:]
        for b in range(min(k+1,max(0,p+x-m))):
            out['one',i,other,b,u+2*(k-b)]=comb(k,b)
        d=a+1 if 2*x>m else max(0,a+2*x-m)
        if u+2*k<2*(a+p+x-m)-max(0,2*x-m-1)-d:
            out['ord1',i,z,k]=1
        for j in range(i+1,n):
            y=h[j];v=z[j]
            check(x<=y)
            dy=a+1 if 2*y>m else max(0,a+2*y-m)
            others=z[:i]+z[i+1:j]+z[j+1:]
            c=p-max(0,m-x-y)
            D=2*(a+p+x+y-m)-max(0,2*y-m-1)-d-dy if x+y<=m else 0
            # z_j=-z_i+V and U=z_i^2+W for the opposite order.
            # Use U itself for the weighted order at the origin.
            N=u+v+2*k
            for b in range(min(v+1,max(0,c,D-N))):
                t=(-1)**(v-b)*comb(v,b)
                for l in range(min(k+1,c-b)):
                    out['op',i,j,others,N,b,l]=t*comb(k,l)
                if N+b<D:
                    out['ord2',i,j,others,N,b,k]=t
    return tuple(out.items())

def constraints(m,h,a,z):
    n=len(h);r=len(z)-n
    R={}
    for p in range(1,min(r,m+1)+1):
        for (k,t),c in traces(z[n:],p):
            for w in orbit(h,z[:n]):
                for key,b in local(m,h,a,p,w,k):
                    update(R,(p,t,key),c*b)
    return R

def split_pair(A,B):
    g=gcd(*A.values(),*B.values())
    if g!=1:
        A={i:y//g for i,y in A.items()}
        B={i:y//g for i,y in B.items()}
    return A,B

@cache
def H(m,h,a,r,d):
    # Domain columns and a second copy of the column basis for
    # null vectors. Include orbit sizes for the averaged monomials.
    table={};out=[];n=len(h)
    for z in mon(h,r,d):
        A=constraints(m,h,a,z)
        E={z:len(orbit(h,z[:n]))}
        while A:
            t=max(A)
            if t not in table:
                table[t]=A,E
                break
            B,F=table[t]
            g=gcd(A[t],B[t]);u=B[t]//g;v=-A[t]//g
            for X,Y in ((A,B),(E,F)):
                if u!=1:
                    for j in X:X[j]*=u
                for j,y in Y.items():update(X,j,v*y)
            A,E=split_pair(A,E)
        else:out.append(primitive(E))
    return out

def rankbasis(rows):
    table={}
    for F in rows:
        G=F.copy()
        while G:
            t=max(G)
            if t not in table:
                table[t]=primitive(G);break
            G=eliminate(G,table[t],t)
    return list(table.values())

def expand(F,h):
    n=len(h)
    den=lcm(*(len(orbit(h,z[:n])) for z in F))
    out={}
    for z,c in F.items():
        O=orbit(h,z[:n])
        for b in O:out[b+z[n:]]=c*(den//len(O))
    return out

def reynolds(z,h):
    n=len(h)
    return tuple(y for g in groups(h) for y in sorted((z[i] for i in g),reverse=True))+tuple(sorted(z[n:],reverse=True))

def merge(A,B,h):
    n=len(h)
    H0={}
    for z,c in A.items():
        for w,b in B.items():
            v=tuple(z[i]+w[i] for i in range(n))+z[n:]+w[n:]
            update(H0,reynolds(v,h),c*b)
    return H0

@cache
def component(m,h,a,s,r,D):
    # Basis from a single pair or the unpaired line.
    n=len(h)
    if not r:return [({(0,)*n:1},0)]
    G=[i for i,x in enumerate(h) if x>m-s]
    Z=[i for i,x in enumerate(h) if s<=x<=m-s]
    M=2 if 2*s<=m else 1
    b=min(M,max(0,a-m+2*s)) if M==2 else min(1,a)
    L=[]
    for d in range(0,D-2*r*len(G)+1):
        for f in H(M,(1,)*len(Z),b,r,d):
            A=expand(f,(1,)*len(Z))
            B={tuple(z[Z.index(i)] if i in Z else 0 for i in range(n))+z[len(Z):]:v
               for z,v in A.items()}
            for i in G:
                for t in range(n,n+r):
                    C={}
                    for z,c in B.items():
                        update(C,z[:i]+(z[i]+2,)+z[i+1:],c)
                        update(C,z[:t]+(z[t]+1,)+z[t+1:],-c)
                    B=C
            B=merge(B,{(0,)*n:1},h)
            if B:L.append((expand(primitive(B),h),d+2*r*len(G)))
    return L

@cache
def Bspace(m,h,a,r,d,s=1):
    n=len(h)
    if not r:return [{v:1} for v in terms(h,d)]
    if 2*s>m+1:return []
    return rankbasis(merge(f,expand(g,h),h)
                     for b in range(r+1) for f,t in component(m,h,a,s,b,d)
                     for g in Bspace(m,h,a,r-b,d-t,s+1))

def degree_check(m,h,a,r,d,full=False):
    A=H(m,h,a,r,d)
    B=Bspace(m,h,a,r,d)
    check(len(B)==len(A),(m,h,a,r,d,len(A),len(B)))
    if full:
        check(len(rankbasis(A+B))==len(A),(m,h,a,r,d,'spaces differ'))
    return (len(mon(h,r,d)),len(B))

def clear():
    for f in [H,Bspace,component,local]:f.cache_clear()

def compare(m,n,R,D,full=False):
    S=[];start=perf_counter()
    for h in combinations_with_replacement(range(1,m),n):
        for a in range(m+1):
            for r in range(1,R+1):
                rows=[degree_check(m,h,a,r,d,full) for d in range(D+1)]
                S.append([list(h),a,r,rows])
            Bspace.cache_clear();component.cache_clear()
        clear()
    b=len(S)*(D+1)
    print('collisions',m,n,b,round(perf_counter()-start,1),flush=True)
    return dict(m=m,n=n,traces=R,weight=D,union_rank=full,blocks=b,rows=S,sha=digest(S))


def run(quick=False):
    if quick:
        cases=[(3,2,2,5),(4,2,2,5),(5,3,1,4)]
    else:
        cases=[(m,2,4,9) for m in range(3,7)]+[(m,3,3,7) for m in range(3,6)]
    return dict(field='Q',bases='averages',columns='heights,a,r,[[source_dim,common_dim]] by weight from zero',
                tests=[compare(*z,True) for z in cases])

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'collisions.json').write_text(
              json.dumps(A,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
