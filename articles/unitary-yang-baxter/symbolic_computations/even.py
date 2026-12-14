"""Exact four-state arc, finite-state checks and tangent minors over F_41."""
from __future__ import annotations
from itertools import product
import numpy as np
import sympy as s
from . import yb as y
from .database import ROOT,save

I=s.I
Z=s.expand_complex((64+I)/(64-I))
P=s.diag(1,1,0,0)
Q=s.eye(4)-P


def mixed(z=Z):
    v=s.Matrix([0,1,2,0])
    return y.clean(z*s.eye(4)+(z*z-z)*(v*v.T)/5)


def crossing(z=Z):
    A=s.eye(4)[:,:2]
    B=s.eye(4)[:,2:]
    W=y.tensor(B,A)*y.flip(2)*mixed(z)*y.tensor(A,B).T
    return y.clean(I*y.tensor(P,P)-I*y.tensor(Q,Q)+W+W.H)


def finite_matrix(A,p=41,ii=9):
    assert (ii*ii+1)%p==0
    def red(x):
        a,b=s.expand_complex(x).as_real_imag()
        v=a+ii*b
        num,den=s.fraction(v)
        assert num.is_Integer and den.is_Integer and int(den)%p
        return int(num)*pow(int(den),-1,p)%p
    return np.array([[red(x) for x in row]for row in A.tolist()],dtype=np.int64)


def pivot_minor(M,p=41):
    B=M.copy()%p
    used=[]
    ids=list(range(len(B)))
    j=0
    det=1
    for c in range(B.shape[1]):
        opts=np.flatnonzero(B[j:,c])
        if not len(opts):continue
        k=j+int(opts[0])
        B[[j,k]]=B[[k,j]]
        ids[j],ids[k]=ids[k],ids[j]
        det=det*int(B[j,c])%p
        B[j]=B[j]*pow(int(B[j,c]),-1,p)%p
        ii=np.flatnonzero(B[j+1:,c])+j+1
        B[ii,c:]=(B[ii,c:]-B[ii,c,None]*B[j,c:])%p
        used.append(c)
        j+=1
    # In the reported row order the determinant needs no row-swap sign.
    return dict(rows=ids[:j],columns=used,rank=j,det=det)


def jacobian(M,p=41):
    E=np.eye(4,dtype=np.int64)
    A,B=np.kron(M,E),np.kron(E,M)
    AB,BA=A@B%p,B@A%p
    J=np.empty((4096,256),dtype=np.int64)
    for k in range(256):
        part=np.zeros((16,16),dtype=np.int64)
        part.flat[k]=1
        U,V=np.kron(part,E),np.kron(E,part)
        col=U@BA+A@V@A+AB@U-V@AB-B@U@B-BA@V
        J[:,k]=col.ravel()%p
    return J


def rank_cert(R):
    M=finite_matrix(R)
    J=jacobian(M)
    z=pivot_minor(J)
    assert z['rank']==229
    assert z['det']!=0
    # Second determinant computation directly on the indicated ordered minor.
    k=J[np.ix_(z['rows'],z['columns'])].copy()%41
    prod=1
    for j in range(229):
        assert k[j,j]
        prod=prod*int(k[j,j])%41
        t=k[j+1:,j]*pow(int(k[j,j]),-1,41)%41
        k[j+1:,j+1:]=(k[j+1:,j+1:]-t[:,None]*k[j,j+1:])%41
    assert prod==z['det']
    return z


def certificate(z):
    R=crossing(z)
    U=mixed(z)
    mu=(P-Q)/2
    assert y.verify(R) and y.exact_zero(R**4-s.eye(16))
    assert y.exact_zero(y.ptr(R)-2*I*(P-Q))
    assert y.exact_zero(y.ptr(R,1)-2*I*(P-Q))
    assert y.enhancement_check(R,mu,I,1)
    assert s.trace(mu)==s.trace(R)==0
    assert y.exact_zero((R+R.H)/2*(R+R.H)/2-y.tensor(P,Q)-y.tensor(Q,P))
    spectrum={str(v):int(t) for v,t in R.eigenvals().items()}
    assert all(t==4 for t in spectrum.values()) and len(spectrum)==4
    values=[]
    for n,want,w in [(1,0,[]),(2,0,[1,1,1]),(2,4,[1,1]),(2,4,[-1,-1]),
                     (3,0,[1,-2]*3),(3,0,[1,2]),(3,0,[1,1,2,2])]:
        val=y.invariant(R,n,w,mu,I,1)
        assert s.simplify(val-want)==0
        values.append([n,w,str(val)])
    a=s.simplify(s.trace(y.flip(4)*R))
    assert s.simplify(a-6*s.re(z)-2*s.re(z*z))==0
    L=len(y.infinitesimal(R))
    assert L==(8 if z==1 else 3)
    return dict(matrix=[[str(x)for x in row]for row in R.tolist()],
            mixed=[[str(x)for x in row]for row in U.tolist()],
            spectrum=spectrum,flip_trace=str(a),trace='0',
            lie_dimension=L,weighted_traces=values,
            Schmidt_rank=y.realign(R).rank(),rank_minor_F41=rank_cert(R))


def main():
    z=Z
    assert s.simplify(z*s.conjugate(z))==1 and z not in (1,-1)
    U=mixed()
    assert y.exact_zero((U-z*s.eye(4))*(U-z*z*s.eye(4)))
    assert (U-z*s.eye(4)).rank()==1 and (U-z*z*s.eye(4)).rank()==3
    gaps=[s.simplify((v-1)*(s.conjugate(v)-1))for v in (z,z**2)]
    assert all(0<g<s.Rational(1,64)for g in gaps)
    assert s.simplify(z*z-z**4)!=0
    assert s.Matrix([[0,1],[2,0]]).det()==-2
    out=dict(z=str(z),gap_squares=list(map(str,gaps)),simple_vector=[0,1,2,0],
        ring='Q(i) reduced at i=9 modulo 41',simple_vector_minor=-2,
        base=certificate(s.S.One),arc=certificate(z))
    save(ROOT/'exact_certificates'/'even_arc.json',out)
    print('27-dimensional families, 229 x 229 determinants',
          [(k,out[k]['rank_minor_F41']['det']) for k in ('base','arc')])


if __name__=='__main__':
    main()

