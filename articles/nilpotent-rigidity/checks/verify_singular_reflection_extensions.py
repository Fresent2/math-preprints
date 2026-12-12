"""Exact symbolic checks for singular reflection-equation extensions.
Run: python verify_singular_reflection_extensions.py (requires sympy).
All q,u,v are symbols, not numerical samples. The computations corroborate
selected examples and local identities; the general proof is in the answer.
Convention: Regelskis–Vlaar arXiv:1803.06491v2, (2.7),(2.8),(3.23),
with the common denominator q-q**(-1)*z removed from check R(z).
"""
import sympy as s
q,u,v=s.symbols('q u v',nonzero=True)

def checkR(n,z):
    R=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            if i==j:
                R[i*n+j,i*n+j]=q-z/q
            else:
                R[j*n+i,i*n+j]=1-z
                R[i*n+j,i*n+j]=(q-1/q)*(z if i<j else 1)
    return R

def residual(n,K,L,vv=v):
    A,B=checkR(n,u/vv),checkR(n,u*vv)
    X,Y=s.kronecker_product(s.eye(n),K),s.kronecker_product(s.eye(n),L)
    return A*X*B*Y-Y*B*X*A

def matrix(n,z,entries):
    M=s.zeros(n)
    for i,j,m in entries:
        M[i-1,j-1]=z**m
    return M

def zero(M):
    return all(s.cancel(e)==0 for e in M)

cases=[('crossing constant',4,[(3,1,0),(2,4,0)],True),
       ('nested constant',4,[(4,1,0),(3,2,0)],True),
       ('increasing with spectral factor',4,[(3,1,1),(4,2,0)],True),
       ('increasing without required factor',4,[(3,1,0),(4,2,0)],False),
       ('rank three, mixed exponent groups',6,[(4,1,1),(6,2,0),(5,3,0)],True)]
for name,n,entries,want in cases:
    X,Y=matrix(n,u,entries),matrix(n,v,entries)
    got=zero(residual(n,X,Y))
    assert got==want, name
    assert X*Y==s.zeros(n)
    print(f'{name}: residual identically zero = {got}; rank = {X.rank()}')

r,t=s.symbols('r t')
M=residual(2,s.Matrix([[r*r,r],[r,1]]),s.Matrix([[t*t,t],[t,1]]),s.Integer(1))
expected=-(q*q-1)*t*(u-1)*(r*r+u)/q
assert s.cancel(M[1,3]-expected)==0
print('Dense rank-one block residual coefficient:',s.factor(M[1,3]))

# Rational ordinary reflection equation, two independent scalar multiples
n=4
P=s.zeros(n*n)
for i in range(n):
    for j in range(n):
        P[j*n+i,i*n+j]=1
J=matrix(n,u,[(1,3,0),(2,4,0)])
X=s.kronecker_product(u*J,s.eye(n));Y=s.kronecker_product(s.eye(n),(1+v)*J)
A=(u-v)*s.eye(n*n)+P;B=(u+v)*s.eye(n*n)+P
assert zero(A*X*B*Y-Y*B*X*A)
print('Rational SP rank-two nilpotent pair: exact residual zero.')
print('All checks passed.')
