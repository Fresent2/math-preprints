"""Exact constant-ray BCD reflection tests. python constant_branch.py"""
import sympy as s

def form(n, eps):
    if eps==1:
        return s.Matrix(n,n,lambda i,j:s.KroneckerDelta(i+j,n-1))
    m=n//2
    return s.BlockMatrix([[s.zeros(m),s.eye(m)],[-s.eye(m),s.zeros(m)]]).as_explicit()

def structures(B):
    n=B.rows
    P=s.zeros(n*n)
    for i in range(n):
        for j in range(n):P[j*n+i,i*n+j]=1
    Bi=B.inv()
    omega=s.Matrix([Bi[i,j] for i in range(n) for j in range(n)])
    beta=s.Matrix([[B[j,i] for i in range(n) for j in range(n)]])
    Q=omega*beta
    return P,Q

def residual_components(B,M):
    n=B.rows;I=s.eye(n); P,Q=structures(B)
    M1=s.kronecker_product(M,I);M2=s.kronecker_product(I,M)
    A=(M1*M1-M2*M2)*P
    D=Q*M2*M2-M2*M2*Q
    C=Q*M1*M2-M1*M2*Q
    F=M1*Q*M2-M2*Q*M1
    E=Q*M2-M2*Q
    eps=1 if B.T==B else -1;k=s.Rational(n,2)-eps
    coeffs={'ab':-A+F,'a':k*A,'bb':C,'b':k*A-k*F-k*C-eps*D+s.trace(M)*E,'1':-k*k*A+eps*k*D}
    return coeffs

def cleared_residual(B,M):
    n=B.rows;I=s.eye(n);P,Q=structures(B)
    eps=1 if B.T==B else -1;k=s.Rational(n,2)-eps
    a,b=s.symbols('a b')
    RR=lambda x:x*(x-k)*s.eye(n*n)-(x-k)*P+x*Q
    M1=s.kronecker_product(M,I);M2=s.kronecker_product(I,M)
    # Full numerator (includes cancelling factor a)
    lhs=RR(a)*M1*RR(b)*M2
    rhs=M2*RR(b)*M1*RR(a)
    return (lhs-rhs).applyfunc(s.expand)

def ranknil(B,r,parity):
    n=B.rows; m=n//2
    # isotropic standard first m span for both chosen forms
    U=s.eye(n)[:,:r]
    # M=U C U^T B with C^T=(eps*parity) C
    eps=1 if B.T==B else -1
    delta=eps*parity
    if delta==1:C=s.eye(r)
    else:
        assert r%2==0
        C=s.BlockMatrix([[s.zeros(r//2),s.eye(r//2)],[-s.eye(r//2),s.zeros(r//2)]]).as_explicit()
    return U*C*U.T*B

def main():
    for n,eps in [(3,1),(5,1),(6,1),(2,-1),(4,-1),(6,-1)]:
        B=form(n,eps);P,Q=structures(B)
        assert P*P==s.eye(n*n) and Q*Q==n*Q and P*Q==eps*Q and Q.rank()==1
        for parity in [1,-1]:
            for r in range(1,n//2+1):
                if eps*parity==-1 and r%2:continue
                M=ranknil(B,r,parity)
                assert M.rank()==r and M*M==s.zeros(n)
                assert B.inv()*M.T*B==parity*M
                assert all(c==s.zeros(n*n) for c in residual_components(B,M).values())
                assert cleared_residual(B,M)==s.zeros(n*n)
                print(f'PASS eps={eps:+d} N={n} parity={parity:+d} rank={r}: full cleared polynomial residual=0')
        # generic square-zero matrix with wrong parity (if any)
        M=s.zeros(n);M[0,n-1]=1
        if all(c==s.zeros(n*n) for c in residual_components(B,M).values()):
            M=s.zeros(n);M[0,1]=1
        res=cleared_residual(B,M)
        if res!=s.zeros(n*n):
            entries=[(i,j,s.factor(res[i,j])) for i in range(n*n) for j in range(n*n) if res[i,j]!=0]
            print(f'NEGATIVE eps={eps:+d} N={n}: wrong-parity square-zero residual entry {entries[0]}')
    # General symbolic identity residual = a times compact numerator
    n=3;B=form(n,1);M=s.Matrix(n,n,s.symbols('m:9'))
    a,b=s.symbols('a b');cc=residual_components(B,M)
    compact=cc['ab']*a*b+cc['a']*a+cc['bb']*b*b+cc['b']*b+cc['1']
    assert (cleared_residual(B,M)-a*compact).applyfunc(s.expand)==s.zeros(n*n)
    print('PASS symbolic N=3 arbitrary M compact coefficient identity')

if __name__=='__main__': main()
