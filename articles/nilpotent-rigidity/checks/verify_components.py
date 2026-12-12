"""Verify three component identities used in the trigonometric proof, with symbolic entries."""
import sympy as S
q,u,v=S.symbols('q u v',nonzero=True)
def a(z):return (1-z)/(q-z/q)
def b(i,j,z):return (q-1/q)*(z if i<j else 1)/(q-z/q)
def R(n,z):
    M=S.zeros(n*n)
    for i in range(n):
        for j in range(n):
            p=i*n+j
            if i==j: M[p,p]=1
            else: M[p,p]=b(i,j,z);M[j*n+i,p]=a(z)
    return M
def res(X,Y):
    n=X.rows; A=R(n,u/v);B=R(n,u*v)
    x=S.kronecker_product(S.eye(n),X); y=S.kronecker_product(S.eye(n),Y)
    return A*x*B*y-y*B*x*A
X=S.Matrix(3,3,S.symbols('x:9'));Y=S.Matrix(3,3,S.symbols('y:9'))
# zero-based i,j,k = 0,1,2; output ii, input jk
r=res(X,Y)[0,5]
expected=a(u*v)*((1-a(u/v))*X[0,1]*Y[0,2]-b(1,2,u/v)*Y[0,1]*X[0,2])
assert S.cancel(r-expected)==0
print('Row constraint: exact residual coefficient verified.')
# chain i<-s<-k plus diagonal entries (column and row constraints exclude reverse arrows)
X=S.diag(*S.symbols('a:3'));Y=S.diag(*S.symbols('b:3'))
x,z,y,w=S.symbols('x z y w');X[0,1]=x;X[1,2]=z;Y[0,1]=y;Y[1,2]=w
r=res(X,Y)[0,6]
assert S.cancel(r+a(u/v)*b(0,1,u*v)*z*y)==0
print('Three-index chain obstruction: exact residual coefficient verified.')
X=S.Matrix(2,2,S.symbols('x:4'));Y=S.Matrix(2,2,S.symbols('y:4'))
r=res(X,Y)[1,1]
assert S.cancel(r-b(0,1,u/v)*(Y[0,1]*X[1,0]-X[0,1]*Y[1,0]))==0
print('Opposite-entry ratio: exact residual coefficient verified.')
