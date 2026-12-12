"""Exact expansion checks used in constant and high-rank proofs."""
import sympy as s
from check_constant_branch import form,structures

a,b=s.symbols('a b')

def clear_R(n,eps,z,P,Q):
 k=s.Rational(n,2)-eps
 return z*(z-k)*s.eye(n*n)-(z-k)*P+z*Q

def run():
 for n,eps in [(3,1),(4,-1),(5,1),(6,-1)]:
  B=form(n,eps);P,Q=structures(B);k=s.Rational(n,2)-eps
  X=s.Matrix(n,n,lambda i,j:(i+1)*(j+2)%7-3)
  Y=s.Matrix(n,n,lambda i,j:(i*i+2*j+3)%5-2)
  I=s.eye(n);X1=s.kronecker_product(X,I);X2=s.kronecker_product(I,X);Y2=s.kronecker_product(I,Y)
  Z=s.kronecker_product(X,Y);XY2=s.kronecker_product(I,X*Y);YX2=s.kronecker_product(I,Y*X)
  ra=clear_R(n,eps,a,P,Q);rb=clear_R(n,eps,b,P,Q)
  actual=(ra*X1*rb*Y2-Y2*rb*X1*ra).applyfunc(s.expand)
  # Denominator a(a-k)b(b-k), preserving every monomial coefficient.
  expanded=(-a*(a-k)*(b-k)*(s.kronecker_product(X*Y,I)-YX2)*P
     -(a-k)*b*(b-k)*(s.kronecker_product(Y,X)-Z)*P
     +a*(a-k)*b*(X1*Q*Y2-Y2*Q*X1)
     +a*b*(b-k)*(Q*Z-Z*Q)
     +(a-k)*(b-k)*(XY2-YX2)
     -eps*(a-k)*b*(X2*Q*Y2-Y2*Q*X2)
     -eps*a*(b-k)*(Q*XY2-YX2*Q)
     +a*b*s.trace(X)*(Q*Y2-Y2*Q)).applyfunc(s.expand)
  assert actual==expanded
  print(f'PASS arbitrary dense X,Y exact full polynomial expansion N={n} eps={eps}')
 print('Tensor-difference lower bound sampled exact ranks:')
 for r in [2,3,4,5]:
  n=r+1;B=s.diag(*([1]*r+[0]))
  candidates=[]
  A=s.zeros(n);A[0,0]=1;candidates.append(A)
  A=s.zeros(n);A[0,r]=1;candidates.append(A)
  A=s.zeros(n);A[r,0]=1;candidates.append(A)
  A=s.zeros(n);A[r,r]=1;candidates.append(A)
  A=s.zeros(n);A[0,1]=1;candidates.append(A)
  for i,A in enumerate(candidates):
   rr=(s.kronecker_product(A,B)-s.kronecker_product(B,A)).rank()
   assert rr>=2*r-2
   print(f'PASS tensor-difference rank r={r} compression_case={i} rank={rr} bound={2*r-2}')

if __name__=='__main__':run()
