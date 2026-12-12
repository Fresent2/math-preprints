#!/usr/bin/env python3
"""Exact checks of the invariant rank-one-leading proof, using polynomial R.
The code verifies general-symbolic projected residuals; the adjacent proof is
uniform in dimension and derives the complete centralizer without an ansatz.
"""
import sympy as s


def setup(n,eps):
    m=n-2
    if eps==1:H=s.eye(m)
    else:
        l=m//2
        H=s.BlockMatrix([[s.zeros(l),s.eye(l)],[-s.eye(l),s.zeros(l)]]).as_explicit()
    G=s.zeros(n);G[0,n-1]=1;G[n-1,0]=eps
    G[1:n-1,1:n-1]=H
    I=s.eye(n);P=s.zeros(n*n)
    for i in range(n):
        for j in range(n):P[i*n+j,j*n+i]=1
    om=s.Matrix([eps*G.inv()[i,j] for i in range(n) for j in range(n)])
    be=s.Matrix([[G[i,j] for i in range(n) for j in range(n)]])
    return G,H,P,om*be,om,be


def zero(A):return all(s.cancel(z)==0 for z in A)


def check(n,eps):
    G,H,P,Q,om,be=setup(n,eps);m=n-2;I=s.eye(n*n);E=s.eye(n)
    av=E[:,0];bv=E[:,-1];alpha=av.T*G;M=av*alpha
    W=s.symbols('w0:'+str(m));Z=s.symbols('z0:'+str(m))
    w=s.Matrix([0,*W,0]);z=s.Matrix([0,*Z,0])
    x,y,A,B=s.symbols('x y A B')
    Nw=av*(w.T*G)-w*alpha;Nz=av*(z.T*G)-z*alpha
    X=x*M+Nw;Y=y*M+Nz;h=(w.T*G*z)[0]
    assert X*Y==-h*M and Y*X==-eps*h*M
    k=s.Rational(n,2)-eps
    Rc=lambda t:t*(t-k)*I-(t-k)*P+t*Q
    X1=s.kronecker_product(X,E);Y2=s.kronecker_product(E,Y)
    vb=s.kronecker_product(bv,bv)
    F=Rc(A)*X1*Rc(B)*Y2*vb-Y2*Rc(B)*X1*Rc(A)*vb
    D=A*(A-k)*B*(B-k)
    c=-1/A;d=1/(A-k);e=-1/B;f=1/(B-k)
    proj=s.eye(n)[1:n-1,:]
    omp=s.kronecker_product(proj,proj)*om
    expected=c*(s.kronecker_product(proj*z,proj*w)-s.kronecker_product(proj*w,proj*z))+d*(1-e)*h*omp
    assert zero(s.kronecker_product(proj,proj)*F-D*expected)
    for j in range(m):
        expected_aW=((A-B+k-1)*x*Z[j]+(A+B-k+1)*y*W[j])/(A*(B-k))
        assert s.cancel(F[j+1]-D*expected_aW)==0
    contract=s.Matrix([[H[i,j] for i in range(m) for j in range(m)]])
    expected_scalar=(c*(eps-1)+m*d*(1-e))*h
    assert zero(contract*expected-s.Matrix([expected_scalar]))
    # An independently reconstructed full centralizer.
    M1=s.kronecker_product(M,E);HH=(Q-P)*M1+M1*(Q-P)
    cols=[]
    for i in range(n):
        for j in range(n):
            Yij=s.zeros(n);Yij[i,j]=1
            Yij2=s.kronecker_product(E,Yij)
            cols.append(s.Matrix(list(HH*Yij2-Yij2*HH)))
    space=s.Matrix.hstack(*cols).nullspace()
    assert len(space)==n
    generators=[E,M]
    for j in range(m):
        ww=E[:,j+1];generators.append(av*(ww.T*G)-ww*alpha)
    assert s.Matrix.hstack(*[s.Matrix(list(t)) for t in generators]).rank()==n
    for T in generators:
        assert HH*s.kronecker_product(E,T)==s.kronecker_product(E,T)*HH
    print('PASS uniform projected residual and full centralizer',n,eps,flush=True)


if __name__=='__main__':
    for n,eps in [(3,1),(4,1),(5,1),(4,-1),(6,-1)]:check(n,eps)
    print('ALL RANK-ONE-LEADING CERTIFICATES PASSED')
