"""Universal I/P/Q algebra certificates and exact finite matrix ranks."""
import sympy as s
from bcd_common import form, tensors, polynomial_R


def product(A, B, n, eps):
    a,b,c=A;d,e,f=B
    return [s.factor(a*d+b*e),
            s.factor(a*e+b*d),
            s.factor(a*f+c*d+eps*(b*f+c*e)+n*c*f)]


def universal():
    n,z=s.symbols('N z')
    for eps in (1,-1):
        k=n/2-eps
        R=lambda x:[1,-1/x,1/(x-k)]
        U=product(R(z),R(-z),n,eps)
        assert s.cancel(U[0]-(1-z**-2))==0 and U[1:]==[0,0]
        crossed=R(k-z)
        crossed=[crossed[0],crossed[2],crossed[1]]
        assert all(s.cancel(x-y)==0 for x,y in zip(crossed,R(z)))
        # Exact eigenvalues on the two flip tracefree sectors and singlet.
        A=z*(z-k);B=-(z-k);C=z
        assert s.expand(A+B-(z-k)*(z-1))==0
        assert s.expand(A-B-(z-k)*(z+1))==0
        assert s.expand(A+eps*B+n*C-(z+k)*(z+eps))==0
        print(f'PASS universal eps={eps}: unitarity, crossing, three eigenvalue polynomials (symbolic N,z)')


def ranks():
    for n,eps in [(3,1),(4,1),(5,1),(6,1),(2,-1),(4,-1),(6,-1),(8,-1)]:
        G=form(n,eps);P,Q,_,_=tensors(G);k=s.Rational(n,2)-eps
        plus=(s.eye(n*n)+P)/2 - (Q/n if eps==1 else s.zeros(n*n))
        minus=(s.eye(n*n)-P)/2 - (Q/n if eps==-1 else s.zeros(n*n))
        singlet=Q/n
        assert plus*plus==plus and minus*minus==minus and singlet*singlet==singlet
        assert plus*minus==s.zeros(n*n) and plus*singlet==s.zeros(n*n) and minus*singlet==s.zeros(n*n)
        dims=[n*(n+1)//2-(1 if eps==1 else 0),n*(n-1)//2-(1 if eps==-1 else 0),1]
        params=sorted(set([s.S.Zero,k,-k,s.S.One,-s.S.One,s.Rational(7,3)]))
        table={}
        for z in params:
            lambdas=[(z-k)*(z-1),(z-k)*(z+1),(z+k)*(z+eps)]
            expected=sum(d for d,L in zip(dims,lambdas) if L!=0)
            RR=polynomial_R(n,eps,z)
            assert RR==lambdas[0]*plus+lambdas[1]*minus+lambdas[2]*singlet
            actual=RR.rank()
            assert actual==expected
            table[str(z)]=actual
        print(f'PASS exact spectral ranks N={n} eps={eps}: {table}')
    # sp2 polynomial has a common factor, and its rational R is an A-type scalar multiple.
    n=2;eps=-1;z=s.symbols('z');G=form(n,eps);P,Q,_,_=tensors(G)
    assert Q==s.eye(4)-P
    assert (polynomial_R(n,eps,z)-(z-1)*(z*s.eye(4)-2*P)).applyfunc(s.expand)==s.zeros(4)
    print('PASS sp2 scalar reduction and polynomial normalization rank-zero point s=1')


def embed12(A,n):return s.kronecker_product(A,s.eye(n))
def embed23(A,n):return s.kronecker_product(s.eye(n),A)
def embed13(A,n):
    G=form(n,1 if n%2 else -1)
    flip=tensors(G)[0]
    P23=s.kronecker_product(s.eye(n),flip)
    return P23*embed12(A,n)*P23


def representation_ybe():
    u=s.Rational(7,3);v=s.Rational(11,5)
    for n,eps in [(3,1),(4,-1)]:
        R12=embed12(polynomial_R(n,eps,u),n)
        R13=embed13(polynomial_R(n,eps,u+v),n)
        R23=embed23(polynomial_R(n,eps,v),n)
        assert R12*R13*R23==R23*R13*R12
        print(f'PASS exact matrix YBE representation check N={n} eps={eps} at u={u},v={v}')


if __name__=='__main__':
    universal();ranks();representation_ybe()
