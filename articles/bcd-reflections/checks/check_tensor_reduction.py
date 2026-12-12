#!/usr/bin/env python3
"""Independent exact checks for BCD quotient reduction and the so(3) proof.
Requires only SymPy. The universal statements are proved in the adjacent notes;
finite matrices below check signs, dimensions and symbolic certificates.
"""
import sympy as s


def form(n,eps):
    if eps==1:
        return s.zeros(n)+s.eye(n)[:,::-1]
    m=n//2
    return s.BlockMatrix([[s.zeros(m),s.eye(m)],[-s.eye(m),s.zeros(m)]]).as_explicit()


def data(G):
    n=G.rows;eps=1 if G.T==G else -1
    P=s.zeros(n*n)
    for i in range(n):
        for j in range(n): P[i*n+j,j*n+i]=1
    omega=s.Matrix([eps*G.inv()[i,j] for i in range(n) for j in range(n)])
    beta=s.Matrix([[G[i,j] for i in range(n) for j in range(n)]])
    return eps,P,omega*beta,omega,beta


def transpose_first(A,G):
    n=G.rows;out=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            E=s.zeros(n);E[i,j]=1
            block=A[i*n:(i+1)*n,j*n:(j+1)*n]
            out+=s.kronecker_product(G.inv()*E.T*G,block)
    return out


def zero(A):
    return all(s.cancel(z)==0 for z in A)


def check_conventions(n,eps):
    G=form(n,eps);_,P,Q,om,be=data(G);I=s.eye(n*n)
    k=s.Rational(n,2)-eps;z=s.symbols('z')
    R=lambda t:I-P/t+Q/(t-k)
    Rc=lambda t:t*(t-k)*I-(t-k)*P+t*Q
    assert P*P==I and Q*Q==n*Q and P*Q==eps*Q and Q*P==eps*Q
    assert Q.rank()==1 and transpose_first(P,G)==Q
    assert zero(transpose_first(R(k-z),G)-R(z))
    assert zero(R(z)*R(-z)-(1-z**-2)*I)
    ranks={str(t):Rc(t).rank() for t in [0,k,-k,1,-1]}
    assert Rc(0).rank()==n*n and Rc(k).rank()==1
    assert Rc(-1).rank()==n*(n+1)//2-eps
    if k!=1:
        assert Rc(1).rank()==n*(n-1)//2+eps
        assert Rc(-k).rank()==n*n-1
    print('PASS conventions and exact spectral ranks',n,eps,ranks)


def check_quotient(n,eps,r):
    G=form(n,eps);_,P,Q,om,be=data(G);I=s.eye(n*n)
    k=s.Rational(n,2)-eps
    a=s.Rational(7,3);b=s.Rational(17,5)
    c=-1/a;d=1/(a-k);e=-1/b;f=1/(b-k)
    X=s.Matrix(n,n,lambda i,j:(i+2)*(j+1)+(3 if i==j else -1))
    pi=s.eye(n)[r:,:];inc=s.eye(n)[:,:r]
    pro=s.kronecker_product(s.eye(n),pi)
    X1=s.kronecker_product(X,s.eye(n))
    full=pro*(I+c*P+d*Q)*X1*(I+e*P+f*Q)*s.kronecker_product(s.eye(n),inc)
    ompi=pro*om;W=pro*(I+c*P)*X1*om
    cols=[];defcols=[]
    for i in range(n):
        for j in range(r):
            p=s.eye(n)[:,i];y=s.eye(n)[:,j]
            pairing=lambda p,y:(p.T*G*y)[0]
            pure=e*s.kronecker_product(X*y,pi*p)+c*s.kronecker_product(y,pi*X*p)+c*e*s.kronecker_product(p,pi*X*y)
            contract=f*pairing(p,y)*W+d*(pairing(X*p,y)+e*pairing(X*y,p)+f*s.trace(X)*pairing(p,y))*ompi
            cols.append(pure+contract);defcols.append(contract)
    assert full==s.Matrix.hstack(*cols)
    assert s.Matrix.hstack(*defcols).rank()<=2
    print('PASS exact quotient expansion and contraction-rank bound',n,eps,r)


def check_left_counterexample():
    n=3;G=form(n,1);_,P,Q,om,be=data(G);I=s.eye(9)
    a,b=s.symbols('a b');k=s.Rational(1,2)
    X=s.zeros(3);X[0,1]=(b+k)/a;X[1,2]=1
    R=lambda t:I-P/t+Q/(t-k)
    pi=s.eye(3)[1:,:];inc=s.eye(3)[:,:1]
    leakage=s.kronecker_product(s.eye(3),pi)*R(a)*s.kronecker_product(X,s.eye(3))*R(b)*s.kronecker_product(s.eye(3),inc)
    assert zero(leakage)
    assert X[1:,1:]!=s.zeros(2) and X*X!=s.zeros(3)
    print('PASS symbolic left-channel counterexample')


def check_so3_centralizer_and_residual():
    G=form(3,1);_,P,Q,om,be=data(G);I=s.eye(9);S=Q-P
    M=s.zeros(3);M[0,2]=1
    N=s.zeros(3);N[0,1]=-1;N[1,2]=1
    M1=s.kronecker_product(M,s.eye(3));H=S*M1+M1*S
    ys=s.symbols('y0:9');Y=s.Matrix(3,3,ys);Y2=s.kronecker_product(s.eye(3),Y)
    sol=s.linsolve(list(H*Y2-Y2*H),ys)
    assert sol==s.FiniteSet((ys[8],-ys[5],ys[2],0,ys[8],ys[5],0,0,ys[8]))
    aa,bb,cc=s.symbols('aa bb cc')
    assert s.expand((aa*s.eye(3)+bb*M+cc*N).det())==aa**3
    u,v,bu,cu,bv,cv=s.symbols('u v bu cu bv cv')
    Rc=lambda z:z*(z-s.Rational(1,2))*I-(z-s.Rational(1,2))*P+z*Q
    K1=s.kronecker_product(bu*M+cu*N,s.eye(3))
    K2=s.kronecker_product(s.eye(3),bv*M+cv*N)
    residual=Rc(u-v)*K1*Rc(u+v)*K2-K2*Rc(u+v)*K1*Rc(u-v)
    expected=cu*cv*(u-v)*(2*u-2*v-1)*(2*u+2*v-1)/4
    assert s.expand(residual[1,5]-expected)==0
    assert zero(residual.subs({cu:0,cv:0}))
    assert any(s.expand(z.subs({bu:0,bv:0,cu:1,cv:1}))!=0 for z in residual)
    print('PASS so3 full centralizer and decisive symbolic residual')
    print('CERTIFICATE',s.factor(residual[1,5]))


if __name__=='__main__':
    for n,eps in [(3,1),(4,1),(5,1),(2,-1),(4,-1)]:check_conventions(n,eps)
    for n,eps,r in [(3,1,1),(4,1,2),(4,-1,2)]:check_quotient(n,eps,r)
    check_left_counterexample()
    check_so3_centralizer_and_residual()
    print('ALL INDEPENDENT TENSOR CHECKS PASSED')
