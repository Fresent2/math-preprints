"""Exact checks of the no-invertibility diagonal reduction for two blocks."""
import sympy as s
from check_constant_branch import form,structures

def reshuffle(D,B):
 n=B.rows;Bi=B.inv();out=s.zeros(n*n)
 # F(X tensor Y)=X_1 Q Y_2. Formula works on an arbitrary tensor operator.
 for i in range(n):
  for j in range(n):
   for k in range(n):
    for l in range(n):
     out[i*n+j,k*n+l]=sum(Bi[a,j]*B[d,k]*D[i*n+d,a*n+l] for a in range(n) for d in range(n))
 return out

def tr1(D,n):
 return s.Matrix(n,n,lambda j,l:sum(D[i*n+j,i*n+l] for i in range(n)))

def main():
 p,q=s.symbols('p q')
 for n,eps in [(3,1),(4,-1),(5,1),(2,-1)]:
  B=form(n,eps);P,Q=structures(B);I=s.eye(n)
  X=s.Matrix(n,n,lambda i,j:(i+2)*(j+3)%11-5)
  Y=s.Matrix(n,n,lambda i,j:(i*i+3*j+2)%7-3)
  D=s.kronecker_product(X,Y)-s.kronecker_product(Y,X)
  C=X*Y-Y*X
  F=reshuffle(D,B)
  assert F==s.kronecker_product(X,I)*Q*s.kronecker_product(I,Y)-s.kronecker_product(Y,I)*Q*s.kronecker_product(I,X)
  assert reshuffle(F,B)==D
  # Test involution on a tensor operator that is not built from two simple tensors.
  W=s.Matrix(n*n,n*n,lambda i,j:(i*7+j*11+i*j)%13-6)
  assert reshuffle(reshuffle(W,B),B)==W
  E=D+p*s.kronecker_product(C,I)*P+q*F
  target=-C-eps*q*(B.inv()*C.T*B)
  assert (tr1(E*P,n)-target).applyfunc(s.expand)==s.zeros(n)
  direct=s.kronecker_product(X,I)*(s.eye(n*n)+p*P+q*Q)*s.kronecker_product(I,Y)-s.kronecker_product(Y,I)*(s.eye(n*n)+p*P+q*Q)*s.kronecker_product(I,X)
  assert (E-direct).applyfunc(s.expand)==s.zeros(n*n)
  print(f'PASS N={n}, eps={eps}: diagonal expansion, partial trace, arbitrary-operator F^2=I')

if __name__=='__main__':main()
