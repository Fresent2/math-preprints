#!/usr/bin/env python3
"""Independent exact audit of the failed closure claim and regularization identity."""
import sympy as s
q,u,v,c,x,y,f,g=s.symbols('q u v c x y f g',nonzero=True)
w=q-1/q

def R(n,z):
    A=s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            a=i*n+j
            if i==j: A[a,a]=q-z/q
            else:
                A[j*n+i,a]=1-z
                A[a,a]=w*(z if i<j else 1)
    return A

def residual(n,X,Y,z=x,t=y):
    A,B=R(n,z),R(n,t)
    X2=s.kronecker_product(s.eye(n),X)
    Y2=s.kronecker_product(s.eye(n),Y)
    return A*X2*B*Y2-Y2*B*X2*A

def zero(A): return all(s.cancel(a)==0 for a in A)

# Generic coefficient identity: no sparsity, square-zero, or constant-RE assumption.
n=3
S=s.Matrix(n,n,s.symbols('s0:9'))
I=s.eye(n); T=R(n,0); S2=s.kronecker_product(I,S)
assert zero(T*T-s.eye(n*n)-w*T)
assert zero(R(n,x)-(1-x)*T-w*x*s.eye(n*n))
diff=residual(n,S+f*I,S+g*I)-residual(n,S,S)
want=w*(g*(y-x)+f*(1-x*y))*(T*S2-S2*T)
assert zero(diff-want)
print('Generic 3x3 matrix S: exact cross-term identity with q,x,y,f,g symbolic passed.')
coef=(g*(y-x)+f*(1-x*y)).subs({x:u/v,y:u*v,f:c/(u-1/u),g:c/(v-1/v)})
assert s.cancel(coef)==0
print('Substitution f(u)=c/(u-u^-1): exact scalar cancellation passed.')

for n,edges in [(3,[(0,1)]),(4,[(0,2),(3,1)]),(6,[(0,4),(2,3),(5,1)])]:
    S=s.zeros(n)
    for j,h in edges:S[h,j]=1
    assert S*S==s.zeros(n)
    assert zero(residual(n,S,S,u/v,u*v))
    U=s.eye(n)+(u-1/u)*S/c
    V=s.eye(n)+(v-1/v)*S/c
    assert zero(residual(n,U,V,u/v,u*v))
    assert s.factor(U.det())==1
    assert zero(U*U.subs(u,1/u)-s.eye(n))
    assert U.subs(u,1)==s.eye(n)
    assert U.subs(u,-1)==s.eye(n)
    print(f'N={n}: nilpotent constant seed, full symbolic {n*n}x{n*n} unipotent residual, determinant, unitarity and regularity passed.')
print('False noncrossing-only closure claim refuted; universal constant-seed regularization verified.')
