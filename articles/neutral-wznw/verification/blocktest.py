"""Independent tests of the critical pencil. Run python blocktest.py 7.
The affine determinant uses PBW reduction in affine_pbw.py only.
The oscillator matrix is built by contractions and transposition.
"""
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as F
from math import prod,factorial
from itertools import groupby
import numpy as np
import sympy as sp
import affine_pbw as ap
p=1000003
def red(x):
    x=F(x)
    return x.numerator*pow(x.denominator,-1,p)%p
def characteristic(A):
    A=A.copy()%p;d=len(A)
    for i in range(d-1):
        inds=np.flatnonzero(A[i+1:,i])
        if not len(inds):continue
        j=i+1+inds[0]
        if i+1!=j:A[[i+1,j],:]=A[[j,i+1],:];A[:,[i+1,j]]=A[:,[j,i+1]]
        c=A[i+2:,i]*pow(int(A[i+1,i]),-1,p)%p
        A[i+2:,:]=(A[i+2:,:]-c[:,None]*A[i+1,:])%p
        A[:,i+1]=(A[:,i+1]+A[:,i+2:]@c)%p
    polys=[np.array([1],dtype=np.int64)]
    for i in range(d):
        r=np.zeros(i+2,dtype=np.int64);r[1:]=polys[-1]
        r[:-1]=(r[:-1]-A[i,i]*polys[-1])%p
        z=1
        for j in range(i-1,-1,-1):
            z=z*int(A[j+1,j])%p
            if not z:break
            r[:j+1]=(r[:j+1]-z*int(A[j,i])%p*polys[j])%p
        polys.append(r)
    return polys[-1]

@lru_cache(None)
def bs(n,q):
    if n<0:return ()
    return tuple(w for w in ap.basis(n) if sum(1-t for r,t in w)==q)
def charge(w):return sum(1-t for r,t in w)
def grade(w):return sum(r for r,t in w)
def data(w):
    j=J=d=S=C=0
    for r,t in w:
        if t==1:j+=r;J+=r**3
        else:d+=r;S+=(1-t)*r**2;C+=r**3
    return j,J,d,S,C
@lru_cache(None)
def norm(w):return prod(r**m*factorial(m) for (r,t),m in Counter(w).items())
def rep(w,remove,add=()):
    u=list(w)
    for y in remove:u.remove(y)
    return tuple(sorted(u+list(add)))
@lru_cache(None)
def lower(w):
    # type: b_r, Q_r, T_r, K_-r. K has coefficient i-l.
    d=defaultdict(lambda:[0,0,0,0])
    A=Counter(w)
    for (a,t),i in A.items():
        if t==1:
            d[a,rep(w,[(a,t)])][0]+=a*i
        for r in range(1,a):
            p=d[r,rep(w,[(a,t)],[(a-r,t)])]
            if t==1:p[1]+=a*i
            else:
                p[2]+=a*i
                p[3]+=(2*a-r)*(t-1)*a*i
        for (b,v),j in A.items():
            if t!=0 and not (t==v==1 and a<=b):continue
            if t==0 and v!=2:continue
            if a==b and t==v and i<2:continue
            p0=d[a+b,rep(w,[(a,t),(b,v)])]
            if t==1:p0[1]+=a*b*i*j if a!=b else F(a*a*i*(i-1),2)
            else:
                p0[2]+=a*b*i*j
                p0[3]+=(b-a)*a*b*i*j
    return d
def mats(n,q,H):
    W=bs(n,q);d=len(W)
    B=[np.zeros((d,d),dtype=np.int64) for _ in range(3)]
    g=defaultdict(list)
    for j,w in enumerate(W):
        r,J,u,S,C=data(w)
        B[0][j,j]=red(3*(H*H*r-J)+2*(-H*S+F(u-C,3)-u*u))
        B[2][j,j]=J+C
        for (a,v),z in lower(w).items():
            g[a,v].append((j,z))
    for (r,v),A in g.items():
        for j,(b,h,x,y) in A:
            z=F(norm(v),norm(W[j]))
            for k,(c,i,t,o) in A:
                B[0][j,k]+=red(-4*z*x*t)
                B[1][j,k]+=red(z*(3*H*(b*(i+t)+(h+x)*c)+y*c+b*o))
                B[2][j,k]+=red(z*3*(h+x)*(i+t))
    return [x%p for x in B]
def pbw(n,q,H,u):
    W=bs(n,q);idx={w:i for i,w in enumerate(W)}
    d=len(W)
    ap.P=p;ap.l=red((F(H)-1)/2);ap.k=red(F(u*u,2)-2)
    ap.J.cache_clear();ap.L.cache_clear()
    A=np.zeros((d,d),dtype=np.int64)
    for j,w in enumerate(W):
        for v,c in ap.I(n,w).items():A[idx[v],j]=c
    return A*red(F(3*u*u,2))%p

def modinv(A):
    a=np.column_stack([A,np.eye(len(A),dtype=np.int64)])%p
    for j in range(len(A)):
        v=np.flatnonzero(a[j:,j])
        if not len(v):raise ValueError('exceptional point')
        k=int(j+v[0])
        if k!=j:a[[j,k]]=a[[k,j]]
        a[j]=a[j]*pow(int(a[j,j]),-1,p)%p
        c=a[:,j].copy();c[j]=0
        a=(a-c[:,None]*a[j])%p
    return a[:,len(A):]

def vacuumf(r,H):
    if r<=1:return F(0)
    W=[w for w in bs(r,0) if all(t!=1 for k,t in w)]
    D=sp.zeros(len(W));T=sp.zeros(len(W),1);G=sp.zeros(len(W))
    for j,w in enumerate(W):
        _,_,d,S,C=data(w)
        D[j,j]=-H*S+sp.Rational(d-C,3)-d*d
        for k,v in enumerate(W):
            D[j,k]-=sum(2*sp.Rational(norm(i),norm(w))*a[2]*lower(v).get((s,i),[0]*4)[2] for (s,i),a in lower(w).items())
        if len(w)==2:
            T[j]=3*H+sum((t-1)*k for k,t in w)
        G[j,j]=norm(w)
    U=(3*r*(H**2-r*r)*sp.eye(len(W))-2*D)
    return sp.factor((T.T*G*U.inv(method='DM')*T)[0,0])

def moments(H,a):
    x=sp.symbols('x')
    for r in range(1,a+1):
        Y=vacuumf(r,H)
        print('f',r,Y,flush=True)
        yield Y

def first(top):
    H=sp.symbols('H');w=sp.symbols('w');x=sp.symbols('x')
    F0=[sp.sympify(s) for s in moments(H,min(7,top))]
    P=[sp.series(f.subs(H,1/w),w,0,2*len(F0)).removeO() for f in F0]
    for j in range(len(F0)-1):
        a=sp.Poly(sp.interpolate([((r+1)**2,f.coeff(w,2*j)) for r,f in enumerate(P[:j+2])],x),x)
        print('coefficient',j,a.as_expr(),flush=True)
        assert all(a.eval((r+1)**2)==f.coeff(w,2*j) for r,f in enumerate(P))
        if j<3:assert a.LC()==[sp.Rational(1,2),sp.Rational(1,5),sp.Rational(4,35)][j]
    return F0
def vacuum(n,H,B,F0):
    W=bs(n,0)
    b=defaultdict(list)
    for i,w in enumerate(W):
        j,J,d,_,_=data(w)
        if not d:b[J].append(i)
    for J,I in b.items():
        e=red(3*(H*H*n-J));U=[k for k in range(len(W)) if k not in I]
        M=B[2][np.ix_(I,I)]
        if U:
            A=(np.eye(len(U),dtype=np.int64)*e-B[0][np.ix_(U,U)])%p
            M=(M+(B[1][np.ix_(I,U)]@modinv(A)%p)@B[1][np.ix_(U,I)])%p
        pred=[]
        for i in I:
            v=Counter(a for a,t in W[i])
            x=3*n*n+F(5,2)*J-F(9,4)*sum(r*r*m*(m+1) for r,m in v.items())
            x+=F(9,4)*H*H*(sum(m*(m+1) for m in v.values())-2*n)
            for r,m in v.items():
                x+=r*m*F(F0[r-1].subs('H',H))
            pred.append(red(x))
        assert np.array_equal(M,np.diag(pred)),(n,H,J,M,pred)
def check(top):
    total=sectors=0
    F0=first(7)
    assert top<=7
    for n in range(top+1):
        for H,u in [(7,3),(11,5),(F(17,3),4)]:
            for q in range(-n,n+1):
                B=mats(n,q,H);W=bs(n,q)
                U=(B[0]+u*B[1]+u*u*B[2])%p
                a=characteristic(U);b=characteristic(pbw(n,q,H,u))
                assert np.array_equal(a,b),(n,q,H,u,a,b)
                if q==0:vacuum(n,H,B,F0)
                total+=len(W);sectors+=1
        print('grade',n,'sectors',sectors,'degrees',total,flush=True)
    print('PASS affine vs oscillator determinants and vacuum corrections modulo',p)
if __name__=='__main__':check(int(sys.argv[1]))

