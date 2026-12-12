#!/usr/bin/env python3
"""Exact independent component audit for the braided Bazhanov--Jimbo RE.
Run with Python >=3.10 and SymPy.  No external input, numeric approximations,
or baseline verification modules are used.
"""
from itertools import permutations
import json
from pathlib import Path
import sympy as S
q,u,v,r,t,w,z = S.symbols('q u v r t w z', nonzero=True)

def a(x): return (1-x)/(q-x/q)
def b(i,j,x): return (q-1/q)*(x if i<j else 1)/(q-x/q)
def R(n,x,clear=False):
    M=S.zeros(n*n)
    den=q-x/q
    for i in range(n):
        for j in range(n):
            c=i*n+j
            if i==j: M[c,c]=1
            else: M[c,c]=b(i,j,x); M[j*n+i,c]=a(x)
    return M*den if clear else M

def residual(X,Y,U=u,V=v,clear=False):
    n=X.rows
    A=R(n,U/V,clear); B=R(n,U*V,clear)
    I=S.eye(n)
    X=S.kronecker_product(I,X); Y=S.kronecker_product(I,Y)
    return A*X*B*Y-Y*B*X*A

def eq(x,y=0):
    assert S.cancel(x-y)==0, S.factor(x-y)

checks=[]
# All six relative orders of three distinct indices, with dense arbitrary X,Y.
X=S.Matrix(3,3,S.symbols('x0:9'))
Y=S.Matrix(3,3,S.symbols('y0:9'))
M=residual(X,Y)
for i,j,k in permutations(range(3)):
    expected=a(u*v)*((1-a(u/v))*X[i,j]*Y[i,k]-b(j,k,u/v)*Y[i,j]*X[i,k])
    eq(M[i*3+i,j*3+k],expected)
checks.append({'name':'row component, all six index orders','count':6,'result':'PASS'})
# A directed 3-cycle is the most dangerous extra support for a proposed chain.
# Its third edge is retained as a symbolic entry and cannot cancel the chain obstruction.
for i,j,k in permutations(range(3)):
    X=S.diag(*S.symbols('du0:3')); Y=S.diag(*S.symbols('dv0:3'))
    xu,xv,yu,yv,cu,cv=S.symbols('xu xv yu yv cu cv')
    X[i,j]=xu; X[j,k]=yu; X[k,i]=cu
    Y[i,j]=xv; Y[j,k]=yv; Y[k,i]=cv
    M=residual(X,Y)
    eq(M[i*3+i,k*3+i],-a(u/v)*b(i,j,u*v)*yu*xv)
checks.append({'name':'chain component including cycle, all orders','count':6,'result':'PASS'})
# Opposite entries of a generic two-dimensional block.
X=S.Matrix(2,2,S.symbols('x0:4'));Y=S.Matrix(2,2,S.symbols('y0:4'))
M=residual(X,Y)
eq(M[1,1],b(0,1,u/v)*(Y[0,1]*X[1,0]-X[0,1]*Y[1,0]))
checks.append({'name':'opposite-entry proportionality','result':'PASS'})
# Coefficients used in reciprocal argument for both N=2 and N=3.
for n in [2,3]:
    A=S.Matrix(n,n,S.symbols('A:'+str(n*n)))
    B=S.Matrix(n,n,S.symbols('B:'+str(n*n)))
    F=R(n,u*u)*S.kronecker_product(S.eye(n),A)-S.kronecker_product(S.eye(n),B)*R(n,u*u)
    for i in range(n):
        for j in range(n):
            if i==j: continue
            E=S.zeros(n);E[j,i]=1
            block=F[i*n:(i+1)*n,j*n:(j+1)*n]
            wanted=a(u*u)*(E*A-B*E)
            for f,g in zip(block,wanted):eq(f,g)
    A=S.diag(*S.symbols('ad:'+str(n)));B=S.diag(*S.symbols('bd:'+str(n)))
    F=R(n,u*u)*S.kronecker_product(S.eye(n),A)-S.kronecker_product(S.eye(n),B)*R(n,u*u)
    for i in range(n):eq(F[i*n+i,i*n+i],A[i,i]-B[i,i])
checks.append({'name':'reciprocal coefficient identities N=2,3','result':'PASS'})
# Dense block at the second parameter 1.  Here R is denominator-cleared.
def dense(x):return S.Matrix([[x*x,x],[x,1]])
M=residual(dense(r),dense(t),u,S.Integer(1),True)
C1=-(q*q-1)*t*(u-1)*(r*r+u)/q
C2=(q*q-1)/q**2*((q*q-1)*t*r*r+(q*q-u)*(1-t*t)*r+t*(u*u-q*q))
eq(M[1,3],C1);eq(M[2,3],C2)
C2decomp=(q*q-1)/q**2*((q*q-u)*(2*r-t*(u+1))+(q*q-1)*t*(r*r+u)-(q*q-u)*r*(t*t+1))
eq(C2,C2decomp)
h=2*r-t*(u+1)
eq((u-1)**2,h*(2*r+t*(u+1))+(t*t+1)*(u+1)**2-4*(r*r+u))
checks.append({'name':'two dense-block residuals and polynomial contradiction certificate','result':'PASS'})
# Full double-cover square-root candidate; it is a negative control.
K=lambda x:S.Matrix([[-x*x,S.I*x],[S.I*x,1]])
M=residual(K(w),K(z),w*w,z*z,True)
nonzero=[(i,j,S.factor(M[i,j])) for i in range(4) for j in range(4) if S.cancel(M[i,j])!=0]
assert len(nonzero)==8
expected=S.I*(q*q-1)*(q*q-w*w)*(z-w)*(w*z-1)/q**2
eq(M[2,3],expected)
checks.append({'name':'full double-cover sqrt candidate rejected','nonzero_entries':len(nonzero),'witness_1based':'(3,4)','witness':str(expected),'result':'PASS'})
# q²!=1 specialization includes nontrivial roots of unity.  Example is exact q=i.
X=S.zeros(4);Y=S.zeros(4)
X[2,0]=u;X[3,1]=1;Y[2,0]=v;Y[3,1]=1
M=residual(X,Y,clear=True)
for e in M:eq(e.subs(q,S.I))
checks.append({'name':'sample q=i (root of unity) solution','result':'PASS'})
# q=1 and q=-1 are separate removable specializations of the spectral matrix.
n=3
X=S.Matrix(n,n,S.symbols('xx0:9'));Y=S.Matrix(n,n,S.symbols('yy0:9'))
P=S.zeros(n*n);T=S.zeros(n*n)
for i in range(n):
    for j in range(n):
        P[j*n+i,i*n+j]=1
        T[j*n+i,i*n+j]=1 if i==j else -1
XX=S.kronecker_product(S.eye(n),X);YY=S.kronecker_product(S.eye(n),Y)
assert P*XX*P*YY-YY*P*XX*P==S.zeros(n*n)
F=T*XX*T*YY-YY*T*XX*T
G=S.zeros(n*n)
for i in range(n):
    for j in range(n):
        if i==j:continue
        E=S.zeros(n);E[i,j]=1
        D=S.eye(n);D[i,i]=-1;D[j,j]=-1
        G+=X[i,j]*S.kronecker_product(E,D*Y-Y*D)
for f,g in zip(F,G):eq(f,g)
checks.append({'name':'q=1 arbitrary K; q=-1 full commutator decomposition','result':'PASS'})
# Independent complete R-symmetry proof starts with TOTAL-row sparsity.
n=3
X=S.Matrix(n,n,S.symbols('zx0:9'));Y=S.Matrix(n,n,S.symbols('zy0:9'))
F=R(n,u/v)*S.kronecker_product(X,Y)-S.kronecker_product(Y,X)*R(n,u/v)
for i in range(n):
    for k in range(n):
        for l in range(n):
            if k==l:continue
            wanted=(1-a(u/v))*X[i,k]*Y[i,l]-b(k,l,u/v)*Y[i,k]*X[i,l]
            eq(F[i*n+i,k*n+l],wanted)
checks.append({'name':'R-symmetry total-row component, including diagonal positions','count':18,'result':'PASS'})
record={'sympy_version':S.__version__,'checks':checks,'status':'ALL PASS'}
print(json.dumps(record,ensure_ascii=False,indent=2))
Path(__file__).with_name('proof_audit_checks.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
