"""Independent operator test of quantum DR eigenvalues, in a prime field.
Python 3.10+, numpy and scipy. Run with -h for options. No imported spectral code.
The JSON file of predicted coefficients is only evaluated after constructing
all eigenvectors and eigenvalues. Matrices act on columns of power sums.
"""
from functools import cache
from collections import Counter
from fractions import Fraction
from math import factorial, prod, comb
from pathlib import Path
import sys, argparse, json, time
import numpy as np
from scipy.sparse import csr_matrix

def parts(n,maxpart):
    if n==0:
        yield ()
    for r in range(min(maxpart,n),0,-1):
        for tail in parts(n-r,r):
            yield (r,)+tail

@cache
def rows(n): return tuple(parts(n,n))
@cache
def index(n): return {a:i for i,a in enumerate(rows(n))}
@cache
def norm(n):
    return np.array([prod(r**q*factorial(q) for r,q in Counter(t).items())%P
                     for t in rows(n)],dtype=np.int64)
def inv(a): return pow(int(a),-1,P)
def mod(x): return x.numerator%P*inv(x.denominator)%P
def adj(A,n):
    z=norm(n)
    return ((A.T*z)%P * np.array([inv(s) for s in z],dtype=np.int64)[:,None])%P

@cache
def cut_join(n):
    # The infinitesimal pencil is F2/2 + epsilon*(J/12 + 1/2880).
    idx=index(n); ii=[]; jj=[]; data=[]; v=[]
    for col,lam in enumerate(rows(n)):
        m=Counter(lam)
        v.append((sum(a**3 for a in lam)*inv(12)+inv(2880))%P)
        def add(parts,x):
            if x:
                ii.append(idx[tuple(sorted(parts,reverse=True))]); jj.append(col); data.append(x%P)
        for a in m:
            rest=list(lam); rest.remove(a)
            for r in range(1,a//2+1):
                add(rest+[r,a-r],a*m[a]*(inv(2) if 2*r==a else 1))
            for b in m:
                if b>a or (a==b and m[b]<2): continue
                other=rest[:]; other.remove(b)
                add(other+[a+b],a*b*m[a]*(m[b]-(a==b))*(inv(2) if b==a else 1))
    d=len(idx)
    return csr_matrix((data,(ii,jj)),shape=(d,d),dtype=np.int64),np.array(v,dtype=np.int64)

@cache
def insert(n,a):
    return np.array([index(n+a)[tuple(sorted(t+(a,),reverse=True))] for t in rows(n)],dtype=np.int64)
@cache
def derivative(n,a):
    return np.array([t.count(a)+1 for t in rows(n)],dtype=np.int64)

def modes(n,a,kmax):
    # Nonzero mode g_{k+1}(a) from degree n to n+a by repeated commutation.
    H0,V0=cut_join(n)
    H1,V1=cut_join(n+a)
    V=(V1[:,None]-V0)%P
    A=np.zeros(V.shape,dtype=np.int64)
    A[insert(n,a),np.arange(len(rows(n)))]=1
    B=[A]
    for s in range(1,kmax+3):
        C=[]
        for j in range(min(s,kmax)+1):
            M=H1@B[j]-(H0.T@B[j].T).T if j<len(B) else 0
            if j: M=M+V*B[j-1]
            C.append(((M%P)*inv(a*(s+j)))%P)
        B=C
        if s>=2:
            yield B[:s-1] # Hamiltonian index k=s-2, order <= k.

def reconstruct(n,kmax):
    # [omega_{-a},g_{k+1}(a)]/a on B_n, then a -> 0 by interpolation.
    # The -a value is the Hall adjoint of the a value.
    d=len(rows(n))
    G=[[np.zeros((d,d),dtype=np.int64) for _ in range(k+1)] for k in range(kmax+1)]
    for a in range(1,kmax+4):
        upper=modes(n,a,kmax)
        lower=modes(n-a,a,kmax) if a<=n else None
        for k,up in enumerate(upper):
            lo=next(lower) if lower is not None else None
            if a>k+3: continue
            weight=inv(2)*prod((-b*b)*inv(a*a-b*b)%P for b in range(1,k+4) if b!=a)%P
            for j,U in enumerate(up):
                M=U[insert(n,a),:]*derivative(n,a)[:,None]
                if lo is not None:
                    M[:,insert(n-a,a)]-=lo[j]*derivative(n-a,a)
                M%=P
                G[k][j]=(G[k][j]+weight*(M+adj(M,n)))%P
    I=np.eye(d,dtype=np.int64)
    assert not np.any((G[0][0]-(n-inv(24))*I)%P)
    H,V=cut_join(n)
    assert np.array_equal(G[1][0],H.toarray()%P)
    assert np.array_equal(G[1][1],np.diag(V))
    for k,g in enumerate(G):
        for A in g: assert np.array_equal(A,adj(A,n))
        for h in range(k):
            for j in range(k+h+1):
                M=sum(A@G[h][j-i] for i,A in enumerate(g) if 0<=j-i<=h)%P
                assert np.array_equal(M,adj(M,n))
    return G

@cache
def hook_remove(lam,r):
    # Strictly decreasing Maya levels with a filled sea below -L.
    L=len(lam); X=[w-i-1 for i,w in enumerate(lam)]
    ans=[]
    for i,u in enumerate(X):
        if u-r < -L or u-r in X: continue
        Y=X[:]; Y[i]-=r; Y.sort(reverse=True)
        ans.append((tuple(y+j+1 for j,y in enumerate(Y) if y+j+1),
                    (-1)**(Y.index(u-r)-i)))
    return ans
@cache
def character(lam,mu):
    if not mu:return int(not lam)
    return sum(s*character(nu,mu[1:]) for nu,s in hook_remove(lam,mu[0]))

def schur(n,G):
    d=len(rows(n))
    S=np.array([[character(lam,mu)%P for lam in rows(n)] for mu in rows(n)],dtype=np.int64)
    B=S*np.array([inv(x) for x in norm(n)],dtype=np.int64)[:,None]%P
    assert np.array_equal(S.T@B%P,np.eye(d,dtype=np.int64))
    A=[[(S.T@M%P)@B%P for M in g] for g in G]
    for g in A:
        assert np.array_equal(g[0],np.diag(np.diag(g[0])))
    return A

def jets(A,m):
    # Choose a combination with pairwise distinct leading values.
    d=A[0][0].shape[0]
    for w in range(2,300):
        L=[sum(pow(w,k,P)*g[j] for k,g in enumerate(A) if j<=k)%P for j in range(len(A))]
        b=np.diag(L[0])
        if len(set(b))==d:break
    else:raise AssertionError("insufficient joint charges")
    R=np.array([[inv(b[col]-b[row]) if row!=col else 0 for col in range(d)]
                for row in range(d)],dtype=np.int64)
    U=[np.eye(d,dtype=np.int64)]
    E=[b]
    eig=[[np.diag(g[0])] for g in A]
    for s in range(1,m+1):
        M=(sum(L[j]@U[s-j] for j in range(1,min(s,len(L)-1)+1))-
           sum(U[s-j]*E[j] for j in range(1,s)))%P
        E.append(np.diag(M))
        U.append(M*R%P)
        for k,g in enumerate(A):
            H=(sum(g[j]@U[s-j] for j in range(min(s,k)+1))-
               sum(U[s-j]*eig[k][j] for j in range(s)))%P
            e=np.diag(H)
            assert np.array_equal(H,np.diag(e)),(s,k)
            eig[k].append(e.copy())
    return eig

def coordinates(lam,m):
    # x/(2*sinh(x/2)) by ordinary formal inversion.
    b=[1]
    for r in range(1,m+1):
        b.append(-sum(b[r-i]*inv(2**i*factorial(i+1)) for i in range(2,r+1,2))%P)
    for r in range(2,m+1):
        delta=sum((2*t-2*i-1)**(r-1)-(-2*i-1)**(r-1) for i,t in enumerate(lam))
        b[r]=(b[r]+delta*inv(2**(r-1)*factorial(r-1)))%P
    return b

def check(n,pred,m,kmax):
    values=jets(schur(n,reconstruct(n,kmax)),m)
    tied=0
    for c,lam in enumerate(rows(n)):
        if np.sum(values[1][0]==values[1][0][c])>1:tied+=1
        q=coordinates(lam,m+kmax+2)
        for k in range(kmax+1):
            for j in range(m+1):
                a=sum(t*prod(q[r] for r in mon) for mon,t in pred[j,k])%P
                assert a==values[k][j][c],(lam,k,j,a,values[k][j][c])
    return tied

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--file',default=str(Path(__file__).with_name("spectra.json")))
    cli.add_argument('--order',type=int,default=16)
    cli.add_argument('--grade',type=int,default=12)
    cli.add_argument('--top',type=int,default=4)
    cli.add_argument('--prime',type=int,default=1000003)
    args=cli.parse_args(); P=args.prime; N=args.grade; K=args.top; m=args.order
    assert 1<=K<=8 and N>=0 and P>max(2*K+5,m+K+3)
    assert all(P%i for i in range(2,int(P**.5)+1))
    assert (P-1)**2*max((len(rows(N))*(K+1)+2*(m+1)),2*(N+K+3)**2+5)<2**63
    assert 2*(P-1)**2*len(rows(N))*(2*m+2*K+3)<2**63
    inp=json.loads(Path(args.file).read_text(encoding='utf8'))
    pred={(j,k):[(tuple(map(int,key.split())),mod(Fraction(val)))
                 for key,val in inp[str(j)][str(k)].items()] for k in range(K+1) for j in range(m+1)}
    start=time.time(); size=tied=0
    for n in range(N+1):
        t=check(n,pred,m,K)
        size+=len(rows(n));tied+=t
        print("grade",n,"states",len(rows(n)),"tied at epsilon=0 for G1",t,
              "seconds",round(time.time()-start,2),flush=True)
    print("PASS modulus",P,"grades 0..",N,"states",size,"tied",tied,
          "indices 0..",K,"orders 0..",m,"coefficients",size*(K+1)*(m+1))

