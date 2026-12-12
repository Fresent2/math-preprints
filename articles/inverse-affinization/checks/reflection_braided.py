"""Raw braided reflection equation, assembled from the tensor action of T."""
from itertools import product
import sympy as s

def hecke(n, q):
    out=s.zeros(n*n)
    for i,j in product(range(n),repeat=2):
        if i==j:
            out[n*i+j,n*i+j]=q
        else:
            out[n*j+i,n*i+j]=1
            if i>j:
                out[n*i+j,n*i+j]=q-1/q
    return out

def raw_braid(n,q,z):
    return (1-z)*hecke(n,q)+(q-1/q)*z*s.eye(n*n)

def residual(Ku,Kv,q,u,v):
    n=Ku.rows
    Bu=raw_braid(n,q,u/v)
    Bv=raw_braid(n,q,u*v)
    U=s.kronecker_product(s.eye(n),Ku)
    V=s.kronecker_product(s.eye(n),Kv)
    return Bu*U*Bv*V-V*Bv*U*Bu

def constant_residual(A,q):
    T=hecke(A.rows,q)
    M=s.kronecker_product(s.eye(A.rows),A)
    return T*M*T*M-M*T*M*T

def is_zero(M):
    return all(s.cancel(x)==0 for x in M)

def cyclic(n,z):
    out=s.zeros(n)
    for i in range(n-1):
        out[i,i+1]=1
    out[n-1,0]=z
    return out

def gauge(K,u,k):
    n=K.rows;k=int(k)
    return (cyclic(n,1/u).inv()**k*K*cyclic(n,u)**k).applyfunc(s.cancel)
