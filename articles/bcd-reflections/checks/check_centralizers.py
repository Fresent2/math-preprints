"""Unconstrained exact centralizers for every leading-rank case and so4."""
import sympy as s
from bcd_common import form,tensors,supported,reflection_residual,is_zero


def centralizer_basis(n,eps,M):
    P,Q,_,_=tensors(form(n,eps))
    M1=s.kronecker_product(M,s.eye(n));H=(Q-P)*M1+M1*(Q-P)
    rows=set()
    for i in range(n):
        for j in range(n):
            A=H[i*n:(i+1)*n,j*n:(j+1)*n]
            if not any(A):continue
            for k in range(n):
                for l in range(n):
                    row=[s.S.Zero]*(n*n)
                    for t in range(n):
                        row[t*n+l]+=A[k,t]
                        row[k*n+t]-=A[t,l]
                    if any(row):
                        pivot=next(x for x in row if x)
                        rows.add(tuple(x/pivot for x in row))
    L=s.Matrix(sorted(rows,key=str))
    return H,[s.Matrix(n,n,list(v)) for v in L.nullspace()]


def check_dimensions():
    cases=[(4,1,2,1),(4,1,2,-1),(5,1,2,1),(5,1,2,-1),
           (6,1,3,1),(4,-1,2,1),(4,-1,2,-1),(6,-1,3,1),
           (8,-1,4,-1),(8,1,4,1)]
    for n,eps,r,tau in cases:
        C=s.eye(r)
        if tau==-1:
            C=s.zeros(r)
            for i in range(0,r,2):C[i,i+1]=1;C[i+1,i]=-1
        M=supported(n,eps,C)
        H,basis=centralizer_basis(n,eps,M)
        expected=[s.eye(n),M]
        if tau==1 and r==2:
            expected.append(supported(n,eps,s.Matrix([[0,1],[-1,0]])))
            if n==4 and eps==1:
                J=s.Matrix([[0,1],[-1,0]]);expected.append(s.diag(J,J))
        assert len(basis)==len(expected)
        assert s.Matrix.hstack(*[s.Matrix(list(E)) for E in expected]).rank()==len(expected)
        for E in expected:
            E2=s.kronecker_product(s.eye(n),E)
            assert H*E2==E2*H
        print(f'PASS unconstrained centralizer N={n} eps={eps} rank={r} support symmetry={tau}: dimension={len(basis)}')


def so4_exception():
    n=4;eps=1;u,v=s.symbols('u v')
    a,b,c,d,A,B,C,D=s.symbols('a b c d A B C D')
    J=s.Matrix([[0,1],[-1,0]])
    M=supported(n,eps,s.eye(2));N=supported(n,eps,J);H=s.diag(J,J)
    X=a*s.eye(n)+b*M+c*N+d*H
    Y=A*s.eye(n)+B*M+C*N+D*H
    assert s.factor(X.det())==(a*a+d*d)**2
    res=reflection_residual(X,Y,u,v,eps)
    certificate=2*(u-v-1)*(u+v-1)*(A*d*v-D*a*u)
    assert s.expand(res[0,1]-certificate)==0
    for sign in (-1,1):
        reduced=s.factor(certificate.subs({a:sign*s.I*d,A:sign*s.I*D}))
        assert reduced!=0
        assert s.expand(reduced+2*sign*s.I*D*d*(u-v)*(u-v-1)*(u+v-1))==0
    print('PASS so4 exceptional centralizer: determinant and decisive no-extra-singular-branch polynomial')
    print('CERTIFICATE so4 residual[0,1] =',s.factor(certificate))


if __name__=='__main__':check_dimensions();so4_exception()
