#!/usr/bin/env python3
"""Independent exact checks for equal-diagonal solutions and regularization.
No baseline module is imported. All residuals keep q,u,v and family parameters
symbolic. Verification is supplemented by the general algebraic proof in
REGULARIZATION_AND_EQUAL_DIAGONAL.md.
"""
import sympy as S
import json
from pathlib import Path
q,u,v,c,tau,alpha=S.symbols('q u v c tau alpha',nonzero=True)
h=lambda x:x-1/x

def rawR(n,z):
    R=S.zeros(n*n)
    for i in range(n):
        for j in range(n):
            a=i*n+j
            if i==j:R[a,a]=q-z/q
            else:
                R[j*n+i,a]=1-z
                R[a,a]=(q-1/q)*(z if i<j else 1)
    return R

def res(X,Y):
    n=X.rows;I=S.eye(n)
    X=S.kronecker_product(I,X);Y=S.kronecker_product(I,Y)
    A=rawR(n,u/v);B=rawR(n,u*v)
    return A*X*B*Y-Y*B*X*A

def eq(x,y=0):assert S.cancel(x-y)==0,S.factor(x-y)
def zero(M):return all(S.cancel(e)==0 for e in M)
checks=[]
# Exact equal-diagonal component in both index orders.
x,y,a,b=S.symbols('x y a b')
M=res(S.Matrix([[1,x],[y,1]]),S.Matrix([[1,a],[b,1]]))
eq(M[0,1],(q*q-1)*u*(h(v)*x-h(u)*a))
eq(M[3,2],(q*q-1)*u/q**2*(h(v)*y-h(u)*b))
checks.append({'name':'equal-diagonal component in both index orders','result':'PASS'})
# General matrix identity, before any sparsity or scalar-square assumption.
n=3;A=S.Matrix(n,n,S.symbols('a:9'));T=rawR(n,0);A2=S.kronecker_product(S.eye(n),A)
C=T*A2*T*A2-A2*T*A2*T;D=T*A2*A2-A2*A2*T
pred=h(u)*h(v)*(1-u/v)*((1-u*v)*C+(q-1/q)*u*v*D)
M=res(S.eye(n)+h(u)*A,S.eye(n)+h(v)*A)
for f,g in zip(M,pred):eq(f,g)
checks.append({'name':'universal Hecke residual identity for dense symbolic 3x3 A','entries':81,'result':'PASS'})
M=res(A,A);pred=(1-u/v)*((1-u*v)*C+(q-1/q)*u*v*D)
for f,g in zip(M,pred):eq(f,g)
checks.append({'name':'constant spectral versus constant reflection residual identity','entries':81,'result':'PASS'})
# Generic invertible crossing solution (the decisive independent counterexample).
n=4;A=S.zeros(n);A[2,0]=A[1,3]=1
X=A+c/h(u)*S.eye(n);Y=A+c/h(v)*S.eye(n)
assert zero(res(X,Y));eq(X.det(),(c/h(u))**n)
assert A*A==S.zeros(n)
checks.append({'name':'invertible crossing regularization, full 16x16 residual','entries':256,'determinant':str((c/h(u))**n),'result':'PASS'})
# The idempotent-completion deformation also regularizes the crossing support.
P=S.diag(0,0,1,1)
X=A+alpha*P+alpha*(alpha-u)/h(u)*S.eye(n)
Y=A+alpha*P+alpha*(alpha-v)/h(v)*S.eye(n)
assert zero(res(X,Y))
checks.append({'name':'crossing idempotent-completion deformation','entries':256,'result':'PASS'})
# Non-nilpotent equal-diagonal branch with all anti-diagonal weights symbolic.
for n in [4,6]:
    weights=list(range(1,n//2+1));weights+= [tau/S.Integer(x) for x in reversed(weights)]
    A=S.zeros(n)
    for j,a in enumerate(weights):A[n-1-j,j]=a
    assert A*A==tau*S.eye(n)
    M=res(S.eye(n)+h(u)*A,S.eye(n)+h(v)*A)
    assert zero(M)
    checks.append({'name':f'weighted antidiagonal equal-diagonal branch N={n}','entries':n**4,'result':'PASS'})
# Wrong matching but A²=I does not suffice; constant RE is independently needed.
A=S.zeros(4)
for j,i in enumerate([1,0,3,2]):A[i,j]=1
assert A*A==S.eye(4)
M=res(S.eye(4)+h(u)*A,S.eye(4)+h(v)*A)
assert not zero(M)
witness=next((i,j,str(S.factor(M[i,j]))) for i in range(16) for j in range(16) if S.cancel(M[i,j])!=0)
checks.append({'name':'wrong perfect matching rejected despite A²=I','witness':witness,'result':'PASS'})
record={'sympy_version':S.__version__,'checks':checks,'status':'ALL PASS'}
print(json.dumps(record,indent=2,ensure_ascii=False))
Path(__file__).with_name('regularization_checks.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
