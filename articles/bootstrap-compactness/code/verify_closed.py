"""All-spin certificate for the d=4 homogeneous six-monomial sum.
Only Python >= 3.10 is needed. Integer/ rational operations throughout.
The first test proves positivity on the infinite lattice. The second is
a finite, independent normalization check in the ordinary z expansion.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
from pathlib import Path
import json
FILE=Path(__file__).resolve().parents[1]/"certificates"/"closed_newton.json"
PAIRS=((4,2),(4,0),(2,0))

def check(ok,msg):
    if not ok: raise ArithmeticError(msg)

@lru_cache(None)
def F(k,i,j):
    """M_ij(k)/b_k from the formal residue recurrence."""
    t=k*(k+1)
    if i<j:return (-1)**(i+j+k)*F(k,j,i)
    if j:return (F(k,i,j-1)-F(k,i-1,j))/2
    if i==0:return Q(1-k%2)
    if i==1:return Q(t if k%2==0 else 1)
    return (2*(t-i*(i-1))*F(k,i-1,0)+F(k,i-1,1))/(2*i-1)**2

@lru_cache(None)
def B(m,n):
    return sum(4**(i+j)*(F(m,i,j)*F(n,i-1,j)-F(m,i-1,j)*F(n,i,j))
               for i,j in PAIRS)
def legnorm(k):
    r=k//2
    return Q(comb(2*r,r)**2*(k*k if k%2 else 1),16**r*comb(2*k,k))
def p_weight(n,ell):
    # dimensions 6+2*n+ell with n=0,1,2,... and ell even
    m=n+2+ell
    return (ell+1)*legnorm(m)*legnorm(n+1)*B(m,n+1)

def newton(e,i,j):
    return sum((-1)**(i+j-x-y)*comb(i,x)*comb(j,y)*B(2+e+2*x+2*y,1+e+2*x)
               for x in range(i+1) for y in range(j+1))

def kseries(h,N):
    a=Q(1)
    for j in range(N):
        yield a
        a*=Q((h+j)**2,(2*h+j)*(j+1))

def direct_check(N=16):
    # Multiply the graph function by (z-w)/(zw).
    # On the RHS directly sum antisymmetric products of hypergeometrics.
    lhs=[[Q(0)]*N for i in range(N)]
    rhs=[[Q(0)]*N for i in range(N)]
    def wedge(mat,c,p,f,q,g):
        for i,a in enumerate(f,p):
            for j,b in enumerate(g,q):
                mat[i][j]+=c*a*b
                mat[j][i]-=c*a*b
    for i in [0,2,4]:
        for j in [0,2,4]:
            if i==j: continue
            h=i+j+1
            a=Q(1);f=[]
            for l in range(N-h+1):
                f.append(a)
                a*=Q(2*i+1+2*l,2*l+2)
            wedge(lhs,1,h,f[:-1],h-1,f)
    for n in range(N-3):
        for l in range(0,N-n-3,2):
            h=n+3+l
            g=n+2
            v=p_weight(n,l)
            check(v>0,"low primary is not positive")
            wedge(rhs,v/(l+1),h,list(kseries(h,N-h)),g,list(kseries(g,N-g)))
    check(lhs==rhs,"ordinary bivariate series mismatch")
    return N*N

def verify(file=FILE,verbose=True):
    d=json.loads(Path(file).read_text(encoding="ascii"))
    check(d["degree"]==12 and d["pairs"]==[list(t) for t in PAIRS],"metadata")
    stats=[]
    for e in range(2):
        a=[newton(e,i,j) for i in range(13) for j in range(13-i)]
        check([str(c) for c in a]==d["coefficients"][e],"wrong Newton data")
        check(all(c>=0 for c in a) and a[0]>0,"Newton test")
        check(a[0]==[96,Q(352,3)][e],"constant")
        stats.append({"m_parity":e,"positive":sum(x>0 for x in a),
                      "zero":a.count(0),"constant":str(a[0])})
        # first two unused layers, as a cross-check of the degree bound
        for i in range(15):
            for j in range(max(0,13-i),15-i):
                check(newton(e,i,j)==0,"degree check")
    out={"all_spin_Newton":stats,"ordinary_coefficients_cross_checked":direct_check()}
    if verbose:print(json.dumps(out,sort_keys=True))
    return out
if __name__=="__main__":verify()

