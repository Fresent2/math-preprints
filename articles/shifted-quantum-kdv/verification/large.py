"""Exact finite-field certificate for the two inverse-series sequences.
Requires python-flint 0.9.0 and numpy. All truncated polynomials have the same
prime modulus. The only raw int64 reductions are the indicated dot products.
"""
from flint import nmod_poly as Poly
import math, time, argparse, json, hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np

def inv(A,n):
    return A.inverse_series_trunc(n)

def exponential(L,N,p):
    A=Poly([1],p)
    m=1
    while m<N:
        m=min(2*m,N)
        logA=A.derivative().mul_low(inv(A,m-1),m-1).integral()
        A=A.mul_low(L.truncate(m)+1-logA,m)
    assert A.derivative()==A.mul_low(L.derivative(),N-1)
    return A

def run(N,p,s,basis):
    assert all(p%d for d in range(2,math.isqrt(p)+1)) and p>N+3
    assert (N+1)*(p-1)**2<2**63
    assert 1<=s<=N+1
    start=time.time()
    fact=[1]
    for r in range(1,N+3):fact.append(fact[-1]*r%p)
    iv=[pow(fact[-1],-1,p)]
    for r in range(N+2,0,-1):iv.append(iv[-1]*r%p)
    iv.reverse()
    B=inv(Poly(iv[1:],p),N+2)
    L=[0]*(N+1)
    for d in range(1,N+1,2):L[d]=-int(B[d+1])*fact[d-1]%p
    rho=exponential(Poly(L,p),N+1,p)
    X=Poly([int(rho[i])*iv[i+1]%p for i in range(N+1)],p) # X(t)/t
    V=inv(X,N+1)
    print("N",N,"p",p,"step",s,"Stirling exponential ready",flush=True)
    def to_array(A,n):
        y=np.fromiter(A,dtype=np.int64)
        if len(y)<n:y=np.pad(y,(0,n-len(y)))
        return y
    small=np.empty((s,N+1),dtype=np.int64)
    K=Poly([1],p)
    for i in range(s):
        K=K.mul_low(V,N+1)
        small[i]=to_array(K,N+1)
    # K=V^s.  For each 0<=i<s and m=h+i, only [x^m] V^h V^(i+1) is used.
    A=Poly([1],p)
    out=[]
    for h in range(0,N+1,s):
        if h: A=A.mul_low(K,N+1)
        a=to_array(A.truncate(min(h+s,N+1)),min(h+s,N+1))[::-1].copy()
        for i in range(min(s,N+1-h)):
            m=h+i
            out.append(int(a[-m-1:]@small[i,:m+1])%p)
    # out[m]=[x^m]T'(x), and G = -1/T'.
    G=-inv(Poly(out,p),N+1)
    unseen=[]; missing=[]
    digest=hashlib.sha256()
    for m,c in enumerate(out):
        a=c*fact[m+1]%p
        g=int(G[m])*fact[m]%p
        if not a: unseen.append(m)
        if not g and m: missing.append(m)
        digest.update(f"{m} {a} {g}\n".encode('ascii'))
        if str(m) in basis:
            raw=Fraction(basis[str(m)]['1'][str(m+3)])
            assert (a*raw.denominator-raw.numerator)%p==0
    print("seconds",round(time.time()-start,3),"zeros a",unseen,"zeros g",missing,flush=True)
    print("sha256 of ASCII rows m a_m g_m with g_0=-1",digest.hexdigest(),flush=True)
    return set(unseen),set(missing)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--order',type=int,default=100000)
    cli.add_argument('--prime',type=int,nargs="+",default=[1000003,1000033])
    cli.add_argument('--step',type=int,default=192)
    cli.add_argument('--file',default=str(Path(__file__).with_name('spectra22.json')))
    args=cli.parse_args()
    basis=json.loads(Path(args.file).read_text(encoding="utf8")) if args.file else {}
    data=[run(args.order,p,args.step,basis) for p in args.prime]
    assert not set.intersection(*(x for x,y in data))
    assert not set.intersection(*(y for x,y in data))
    print("PASS nonzero a_0..a_M and g_1..g_M, M =",args.order,
          "elementary rank bound",((args.order+2)//2+1)**2-1)


