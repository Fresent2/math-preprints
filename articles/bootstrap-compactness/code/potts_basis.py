"""Integer interpolation of exact radial actions for the 3d S3 system."""
from itertools import product
from math import comb,factorial
from functools import lru_cache
from fractions import Fraction as Q
from collections import defaultdict
from verify_bernstein import S,check
def powers(N):
    return [(i,j,k) for i in range(N+1) for j in range(N+1-i) for k in range(N+1-i-j)]
def cols(N,par):
    return [(n-j,j) for n in range(par,N+1,2) for j in range(n//2+1)]

@lru_cache(None)
def raw(h2,e,N):
    # A + B sqrt(2) encodes 4^n n! C_n(h2/2,e) for n=0..N.
    v=[(1,0)]
    for n in range(N):
        a,b=v[n]
        A,B=-4*(n+e)*a,-4*(n+e)*b
        fac=1
        for l in range(n+1):
            u,w=v[n-l]
            t=2*h2*comb(2*l,l)*fac
            A+=t*2*w
            B+=t*u
            fac*=n-l
        v.append((A,B))
    return v

def node(E,j,e,N):
    # scale 4^(2N)*N!, including the angular weight denominator 4^j
    order=cols(N,1)+cols(N,0)
    out=[[0,0] for t in order]
    for l in range(j+1):
        m=2*l-j
        f=raw(E+m,e,N); g=raw(E-m,e,N)
        mult=comb(2*l,l)*comb(2*j-2*l,j-l)
        for t,(u,v) in enumerate(order):
            r=mult*4**(2*N-j-u-v)*factorial(N)//(factorial(u)*factorial(v))
            a,b=f[u];c,d=g[v]
            out[t][0]+=r*(a*c+2*b*d)
            out[t][1]+=r*(a*d+b*c)
    return out

@lru_cache(None)
def falling(n):
    if n==0:return [1]
    loc=[0]*(n+1)
    for i,x in enumerate(falling(n-1)):
        loc[i]-=(n-1)*x
        loc[i+1]+=x
    return loc

@lru_cache(None)
def basis(N):
    """Interpolate on the simplex, then convert Newton to power coefficients.
    The total degree <=N follows from the angular moment identity."""
    keys=powers(N)
    width=len(cols(N,0)+cols(N,1))
    table={p:node(*p,N) for p in keys}
    target={t:[[0,0] for i in range(width)] for t in keys}
    denom=4**(2*N)*factorial(N)**2
    for i,j,k in keys:
        a=[[0,0] for _ in range(width)]
        for d,e,f in product(range(i+1),range(j+1),range(k+1)):
            r=(-1)**(i+j+k-d-e-f)*comb(i,d)*comb(j,e)*comb(k,f)
            for z,(x,y) in zip(a,table[d,e,f]):
                z[0]+=r*x;z[1]+=r*y
        for u,v,w in product(range(i+1),range(j+1),range(k+1)):
            r=(falling(i)[u]*falling(j)[v]*falling(k)[w]*factorial(N)
                //(factorial(i)*factorial(j)*factorial(k)))
            if not r:continue
            for z,(x,y) in zip(target[u,v,w],a):
                z[0]+=r*x;z[1]+=r*y
    return target,denom
def actions(N,fun):
    o=cols(N,1);e=cols(N,0)
    q=len(o)
    check(len(fun)==2*q+len(e) and all(type(z) is int for z in fun),"functional size")
    f=fun[:q];g=fun[q:q*2];h=fun[2*q:]
    rows={'S':f+h,'V':[a+b for a,b in zip(f,g)]+[-2*a for a in h],
          'A':[-a for a in g+h]}
    table,norm=basis(N)
    out={}
    for name,r in rows.items():
        c={}
        for key,raws in table.items():
            a=sum(u*t for (u,v),t in zip(raws,r)); b=sum(v*t for (u,v),t in zip(raws,r))
            if a or b:c[key]=S(Q(a,norm),Q(b,norm))
        out[name]=c
    return out

