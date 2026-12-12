"""Independent original RV equation built directly from R_q matrix units."""
import sympy as s

def original_rq(n,q):
    R=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            R[i*n+j,i*n+j]=q if i==j else 1
            if i<j:
                R[i*n+j,j*n+i]=q-1/q
    return R

def flip(n):
    P=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            P[j*n+i,i*n+j]=1
    return P

def raw_r(n,q,z):
    P=flip(n)
    return original_rq(n,q)-z*P*original_rq(n,1/q)*P

def residual(Ku,Kv,q,u,v):
    n=Ku.rows;P=flip(n)
    Rx=raw_r(n,q,u/v)
    Ry=raw_r(n,q,u*v)
    U=s.kronecker_product(Ku,s.eye(n))
    V=s.kronecker_product(s.eye(n),Kv)
    return P*Rx*P*U*Ry*V-V*P*Ry*P*U*Rx
