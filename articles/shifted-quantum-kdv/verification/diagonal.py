"""Independent constant-term method for T' and its reciprocal using Graeffe steps.
Python 3.10+, python-flint 0.9.0, numpy. No code shared with large.py.
The two algorithms give the same lossless SHA-256 check over the coefficient list.
"""
from flint import nmod_poly
from math import isqrt
import numpy as np
from hashlib import sha256
import argparse,time

def series_X_over_z(n,p):
    # X(z)/z. Obtain first the derivative of log(rho).
    def pol(v): return nmod_poly(v,p)
    inv=[0,1]
    for j in range(2,n+3):
        inv.append(p-(p//j)*inv[p%j]%p)
    F=[1]
    for j in range(1,n+3): F.append(F[-1]*inv[j]%p)
    B=pol(F[1:]).inverse_series_trunc(n+2)
    H=[0]*n
    for j in range(1,n+1,2):
        H[j-1]=-int(B[j+1])*pow(F[j],-1,p)%p
    # solve R'=H R using a doubling correction, (Rnew/R)'=H-R'/R.
    R=pol([1])
    H=pol(H)
    d=1
    while d<n+1:
        d=min(2*d,n+1)
        error=(H.truncate(d-1)*R-R.derivative()).truncate(d-1)
        delta=error.mul_low(R.inverse_series_trunc(d-1),d-1).integral()
        R=(R*(delta+1)).truncate(d)
    assert H.mul_low(R,n)==R.derivative()
    return pol([int(R[j])*F[j+1]%p for j in range(n+1)]),F

def diagonal(n,p,X,verbose=False,variant=False):
    # chi = CT_z 1/(X(z)/z-y/z). In the code X denotes X(z)/z.
    # At scale d=2^s, index [i+1,j] means z^i y^j, weight d*i+j.
    # The numerator P has y degree < d, the denominator Q degree <= d.
    def pad(A,N):
        assert len(A)<=N
        b=np.zeros(N,dtype=np.int64)
        b[:len(A)]=np.fromiter(A,dtype=np.int64,count=len(A))
        return b
    P=np.zeros((n+2,2),dtype=np.int64)
    Q=P.copy()
    P[1,0]=1
    Q[1:,0]=pad(X,n+1)
    Q[0,1]=p-1
    if variant:
        Q.fill(0)
        Q[1,0]=1
        P[1:,0]=pad(X.inverse_series_trunc(n+1),n+1)
        Q[:-1,1]=(-P[1:,0])%p
    d=1
    while d<=n:
        # Kronecker encoding uses 2*d+1 slots, enough for y-degree 2*d.
        height=n//d+2
        width=2*d+1
        def flat(A,reflect=False):
            tmp=np.zeros((height,width),dtype=np.int64)
            tmp[:,:d+1]=A
            if reflect: tmp[::2]*=-1 # z-exponents -1,1,3,...
            return nmod_poly(tmp.ravel().tolist(),p)
        B=flat(Q,True)
        def shrink(A):
            # Product starts at exponent -2. Keep only even exponents
            # -2,0,...,2*floor(n/(2*d)). Rows above these never contribute.
            rows=n//(2*d)+2
            end=(2*rows-1)*width
            grid=pad(flat(A).mul_low(B,end),end).reshape((-1,width))
            result=grid[::2].copy()
            # All discarded entries have weight > n. Keeping the harmless
            # extra triangle in the last rows improves vectorization.
            return result
        P,Q=shrink(P),shrink(Q)
        d*=2
        if verbose:print("scale",d,"shape",P.shape,flush=True)
        assert not P[0].any() and not Q[0,:d].any() and Q[1,0]==1
    # No negative exponents remain modulo y^(n+1).
    a=nmod_poly(P[1,:n+1].tolist(),p)
    b=nmod_poly(Q[1,:n+1].tolist(),p)
    U=a.mul_low(b.inverse_series_trunc(n+1),n+1)
    G=-b.mul_low(a.inverse_series_trunc(n+1),n+1)
    assert U.mul_low(G,n+1)==nmod_poly([-1],p)
    return U,G

def run(n,p,verbose=False,variant=False):
    assert p>n+3 and all(p%j for j in range(2,isqrt(p)+1))
    start=time.time()
    X,F=series_X_over_z(n,p)
    print("start",n,p,"variant",variant,flush=True)
    U,G=diagonal(n,p,X,verbose,variant)
    # Independent Lagrange checks by binary powering, no Graeffe steps.
    V=X.inverse_series_trunc(n+1)
    Xdd=X.left_shift(1).derivative().derivative()
    ix={0,1,2,3,23,239,240,241,479,480,481,101516,200000,n//2,n-1,n}
    for m in sorted(ix):
        if m<0 or m>n:continue
        powm=V.truncate(m+1).pow_trunc(m,m+1)
        assert powm.mul_low(V,m+1)[m]==U[m],m
        if m:assert (int(powm.mul_low(Xdd,m)[m-1])+m*int(G[m]))%p==0,m
    print("binary-power sample OK",sorted(m for m in ix if 0<=m<=n))
    digest=sha256()
    azeros=[];gzeros=[];f=1
    for m in range(n+1):
        g=int(G[m])*f%p
        f=f*(m+1)%p
        a=int(U[m])*f%p
        if not a:azeros.append(m)
        if not g:gzeros.append(m)
        digest.update(f"{m} {a} {g}\n".encode("ascii"))
    print("seconds",round(time.time()-start,3),"zeros a",azeros,"zeros g",gzeros,flush=True)
    print("sha256 of ASCII rows m a_m g_m with g_0=-1",digest.hexdigest(),flush=True)
    return set(azeros),set(gzeros)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--order',type=int,default=200000)
    cli.add_argument('--prime',type=int,nargs='+',default=[1000003,1000033])
    cli.add_argument('--verbose',action='store_true')
    cli.add_argument("--variant",action="store_true")
    args=cli.parse_args()
    data=[run(args.order,p,args.verbose,args.variant) for p in args.prime]
    assert not set.intersection(*(x for x,y in data))
    assert not set.intersection(*(y for x,y in data))
    print("PASS constant-term verification, order",args.order)


