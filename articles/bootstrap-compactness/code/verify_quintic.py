"""Standard-library check of the 3D epsilon-sector certificate.
First checks a polynomial identity from angular Fourier weights on a unisolvent
grid. It then uses exact Bernstein subdivision on compactified variables.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb, prod
from pathlib import Path
from collections import defaultdict
import json
from verify_bernstein import S,rt,R,check
FILE=Path(__file__).resolve().parents[1]/"certificates"/"quintic_3d.json"
FUN=[26,-414,396,159,-312,219]
ZERO=S(Q(0))
ONE=S(Q(1))

def onevar(h,b,N=5):
    # independent expansion: binomial product for (1+s)^(-b) and the
    # exponential of h*log(rho((1+s)/2)/rho(1/2)).
    f=[ONE];g=[Q(1)]
    for k in range(1,N+1):
        a=ZERO
        for i in range(1,k+1):
            # (1+s)L'(s)=sqrt(2)/sqrt(1-s)
            a+=f[k-i]*rt*(h*Q(comb(2*i-2,i-1),4**(i-1)))
        f.append((a-f[k-1]*(k-1))*Q(1,k))
        g.append(g[-1]*Q(1-k-b,k))
    return [sum((f[j]*g[k-j] for j in range(k+1)),ZERO) for k in range(N+1)]

def direct(e,j,b,fun=FUN):
    total=ZERO
    for a in range(j+1):
        m=2*a-j
        w=Q(comb(2*a,a)*comb(2*(j-a),j-a),4**j)
        f=onevar(Q(e+m,2),b);g=onevar(Q(e-m,2),b)
        cols=[f[n-k]*g[k] for n in [1,3,5] for k in range(n//2+1)]
        total+=w*sum((v*u for u,v in zip(fun,cols)),ZERO)
    return total

def readpoly(file,fun=FUN):
    c=json.loads(Path(file).read_text(encoding="ascii"))
    check(c["functional"]==fun and c["variables"]==["E","j","b"],"functional")
    D={(i,j,k):S(Q(a),Q(b)) for i,j,k,a,b in c["terms"]}
    check(len(D)==len(c["terms"]) and all(i>=0 and 0<=j<=4 and k>=0 and i+j+k<=5 for i,j,k in D),"degrees")
    # m^2 and m^4 have spin averages of degrees 2 and 4. Odd averages vanish.
    # The full state action has separate degrees at most (5,4,5).
    for E,j,b in product(range(6),range(5),range(6)):
        value=sum((z*(E**i*j**l*b**k) for (i,l,k),z in D.items()),ZERO)
        check(value==direct(E,j,b,fun),f"state mismatch {E,j,b}")
    return D

def choose(n):
    return range(n+1)

def region(poly,E0,j0,offset,radial=False,tail=False):
    # r=x/(1-x). Scalar/spin-2 tails: E=E0+r. Higher spins:
    # E=5+r, j=4+r*y. Last coordinate t is b=6/5+2t/5.
    out=defaultdict(lambda:ZERO)
    out[0,0,0]=S(Q(offset))
    for (i,j,k),z in poly.items():
        for u in choose(i if radial else 0):
            for v in choose(j if tail else 0):
                out[u+v,v,k]+=z*(comb(i,u)*E0**(i-u)*comb(j,v)*j0**(j-v))
    return out

def paired(poly):
    # Clear the positive denominator 6(b-1/2)(b+1) and subtract the
    # desired margin from each of the three included state actions.
    out=defaultdict(lambda:ZERO)
    specs=[(0,0,[S(Q(-3)),S(Q(3)),S(Q(6))]),
           (2,0,[ZERO,R,R]),(2,2,[ZERO,-4*R,8*R])]
    for h,J,factors in specs:
        D=dict(poly)
        D[0,0,0]=D.get((0,0,0),ZERO)-1
        for (i,j,k),z in D.items():
            for u in choose(i):
                for p,c in enumerate(factors):
                    out[0,0,k+u+p]+=z*c*(comb(i,u)*h**(i-u)*J**j)
    return out

def bernstein(raw,degs,start=Q(6,5),length=Q(2,5)):
    I,J,K=degs
    # (1-x)^I r^i = B_i^I(x)/binom(I,i); y and t are ordinary coordinates
    out={s:ZERO for s in product(*map(choose,degs))}
    for (i,j,k),z in raw.items():
        check(0<=i<=I and 0<=j<=J and 0<=k<=K,"chart degree")
        if z==ZERO: continue
        for l in range(j,J+1):
            a=Q(comb(l,j),comb(J,j)*comb(I,i))
            for t in choose(K):
                bt=sum(Q(comb(k,n)*comb(t,n),comb(K,n))*start**(k-n)*length**n for n in choose(min(t,k)))
                out[i,l,t]+=z*(a*bt)
    return out

def halves(B,degs,axis):
    L={};H={}
    loc=list(map(choose,degs))
    loc[axis]=[0]
    for key in product(*loc):
        def ix(n):
            a=list(key);a[axis]=n
            return tuple(a)
        d=degs[axis]
        row=[B[ix(v)] for v in choose(d)]
        for n in choose(d):
            L[ix(n)]=row[0]
            H[ix(d-n)]=row[-1]
            row=[(r+s)*Q(1,2) for r,s in zip(row,row[1:])]
    return L,H

def prove(B,degs,depth=0,path=""):
    if all(v.sign()>=0 for v in B.values()):
        return 1,len(B),sum(v.sign()==0 for v in B.values()),depth
    check(depth<42,"inconclusive subdivision "+path)
    corners=product(*[(0,d) for d in degs])
    for key in corners:check(B[key].sign()>=0,"negative corner at "+path+" "+str(key))
    # Deterministic cyclic bisection; axis t need only be split infrequently.
    cyc=[a for a in [0,1,0,1,2] if degs[a]]
    k=cyc[depth%len(cyc)]
    a,b=halves(B,degs,k)
    L=prove(a,degs,depth+1,path+str(k)+"L")
    H=prove(b,degs,depth+1,path+str(k)+"R")
    return L[0]+H[0],L[1]+H[1],L[2]+H[2],max(L[3],H[3])

def verify(file=FILE,verbose=True):
    D=readpoly(file)
    cases=[
        ("identity+550",region(D,Q(0),Q(0),550),(0,0,5)),
        ("stress ground+170",region(D,Q(3),Q(2),170),(0,0,5)),
        ("epsilon pair-1",paired(D),(0,0,7)),
        ("j=0 E>=3",region(D,Q(3),Q(0),-1,True),(5,0,5)),
        ("j=2 E>=19/4",region(D,Q(19,4),Q(2),-1,True),(5,0,5)),
        ("j>=4 E>=j+1",region(D,Q(5),Q(4),-1,True,True),(5,4,5))]
    stats={}
    for name,raw,degs in cases:
        result=prove(bernstein(raw,degs),degs)
        stats[name]=result
        if verbose: print(name,"leaves,entries,zeros,depth:",result,flush=True)
    if verbose:print("EXACT fifth-order certificate PASS")
    return stats
if __name__=="__main__":verify()

