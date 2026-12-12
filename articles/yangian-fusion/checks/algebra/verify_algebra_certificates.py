#!/usr/bin/env python3
"""Exact algebraic certificates and genuine RTT counterexamples.

Only SymPy is needed. Every assertion is exact; no floating point samples are
used as substitutes for identities. The degree certificate is proved in the
accompanying notes, and sharpness is checked for an explicit degree-3 example.
"""
import json
import sympy as S
from pathlib import Path

z, w = S.symbols('z w')
checks = []

def eq(name, expression):
    if isinstance(expression, S.MatrixBase):
        bad = [S.cancel(x) for x in expression if S.cancel(x) != 0]
    else:
        bad = [] if S.cancel(expression) == 0 else [S.cancel(expression)]
    assert not bad, (name, bad[:3])
    checks.append({'name': name, 'status': 'PASS'})

def E(n,i,j):
    x=S.zeros(n); x[i,j]=1; return x

def flip(n):
    x=S.zeros(n*n)
    for i in range(n):
        for j in range(n): x[j*n+i,i*n+j]=1
    return x

# A genuine central RTT representation with a moving rank-one map.
N12=E(3,0,1); N13=E(3,0,2)
Qz=S.eye(3)+N12/z+N13/z**2
Qw=S.eye(3)+N12/w+N13/w**2
T=S.Matrix([0,1,-z])
eq('central coefficients commute',N12*N13-N13*N12)
eq('RTT central quantum factors commute',Qz*Qw-Qw*Qz)
# Explicit full RTT check for auxiliary N=2.
P=flip(2)
R=S.kronecker_product((z-w)*S.eye(4)+P,S.eye(3))
A0z=S.kronecker_product(S.eye(4),Qz)
A1w=S.kronecker_product(S.eye(4),Qw)
eq('full plus-RTT relation N=2',R*A0z*A1w-A1w*A0z*R)
eq('moving T solves same-variable relation',Qz*T-T)
eq('A(z) invertible at all regular points',Qz*(S.eye(3)-N12/z-N13/z**2)-S.eye(3))
assert S.Matrix.hstack(T,N12*T).rank()==2
checks.append({'name':'moving image is not coefficient invariant','status':'PASS','witness':'E12*T=e1 outside C(e2-z*e3)'})
stack=N12.col_join(N13)
ns=stack.nullspace()
assert len(ns)==1 and ns[0]==S.Matrix([1,0,0])
checks.append({'name':'constant Hom equals C*e1','status':'PASS','dimension':1})
T1=T.subs(z,2)
eq('one regular invertible spectral sample passes',Qz.subs(z,2)*T1-T1)
assert N12*T1!=S.zeros(3,1)
checks.append({'name':'same constant map fails full coefficient relation','status':'PASS'})

# A genuine evaluation RTT module with a nonzero auxiliary projection.
# E=U=C^2, W=C trivial.  All maps below have their full tensor types:
# I_E tensor T maps E to E tensor U, while X tensor I_U acts on E tensor U.
Xaux=S.diag(1,0)
Taux=S.Matrix([0,1])
IET=S.kronecker_product(S.eye(2),Taux)
Lvec=S.eye(4)+flip(2)/z
projected_tensor=S.kronecker_product(Xaux,Taux)
eq('true RTT auxiliary-projected relation holds for all z',
   S.kronecker_product(Xaux,S.eye(2))*Lvec*IET-projected_tensor)
# Independently verify the vector evaluation RTT identity, then record the
# nonzero projected map and the failure of the unprojected module condition.
P02=S.zeros(8)
for i in range(2):
    for j in range(2):
        P02+=S.kronecker_product(E(2,i,j),S.eye(2),E(2,j,i))
R01=S.kronecker_product((z-w)*S.eye(4)+flip(2),S.eye(2))
L0=S.eye(8)+P02/z
L1=S.eye(8)+S.kronecker_product(S.eye(2),flip(2))/w
assert all(S.cancel(a)==0 for a in R01*L0*L1-L1*L0*R01)
assert projected_tensor.rank()==1 and Xaux.rank()==Taux.rank()==1
assert Lvec*IET-IET!=S.zeros(4,2)
assert E(2,0,1)*Taux==S.Matrix([1,0])
assert S.Matrix.hstack(Taux,E(2,0,1)*Taux).rank()==2
checks.append({
    'name':'nonzero auxiliary projection loses Yangian invariance information',
    'status':'PASS','full_vector_RTT_verified':True,
    'rank_X':1,'rank_T':1,'rank_X_tensor_T':1,
    'witness':'E12*T=e1 outside C*e2; unprojected all-z residual is nonzero'
})

# Sharp bounded denominator certificate: d-1=2 samples cannot suffice at d=3.
q=(z-4)*(z-5)*(z-6)
h=(z-1)*(z-2)
f=1+h/q
for point in [1,2]: eq(f'degree3 sharpness sample z={point}',f.subs(z,point)-1)
assert S.cancel(f-1)!=0
assert S.degree(S.cancel(q*(f-1)),z)==2
checks.append({'name':'two samples do not certify degree3 denominator','status':'PASS'})
# Check the d=3 Vandermonde certificate independently for arbitrary residual.
c0,c1,c2=S.symbols('c0 c1 c2')
residual=c0+c1*z+c2*z*z
solution=S.solve([residual.subs(z,p) for p in [0,1,2]], [c0,c1,c2],dict=True)
assert solution==[{c0:0,c1:0,c2:0}]
checks.append({'name':'three regular zeros force degree<=2 residual zero','status':'PASS'})

# Indecomposable central RTT module and universal tensor-unit obstruction.
J=E(2,0,1)
M=S.eye(2)+J/z
eq('indecomposable central nilpotent commutes all coefficients',M*J-J*M)
assert J.rank()==1 and J*J==S.zeros(2)
# The commutant is precisely span{I,J}.
x0,x1,x2,x3=S.symbols('x0:4')
X=S.Matrix(2,2,[x0,x1,x2,x3])
sol=S.linsolve(list(X*J-J*X),(x0,x1,x2,x3))
assert sol==S.FiniteSet((x3,x1,0,x3))
checks.append({'name':'indecomposable unit-pair Hom dimension2','status':'PASS','basis':['I','E12']})
assert not any(J==lam*S.eye(2) for lam in [0,1,-1])
# Nonzero scalar leading coefficients times I have rank 2, while J has rank1.
checks.append({'name':'J cannot be scalar-normalized tensor-unit R leading coefficient','status':'PASS','rank_J':1,'nonzero_unit_R_rank':2})

# A nonzero partial target projection can erase coefficient information.
X0=S.diag(1,0)
H=E(2,1,0)
T0=S.Matrix([1,0])
res=(S.eye(2)+H/z)*T0-T0
eq('nonzero projected tensor equation holds',X0*res)
assert res!=S.zeros(2,1)
assert S.Matrix.hstack(T0,H*T0).rank()==2
checks.append({'name':'projected relation does not imply Hom or invariant image','status':'PASS','rank_projection':1})

result={'sympy_version':S.__version__,'checks':checks,'count':len(checks),'status':'ALL PASS'}
print(json.dumps(result,ensure_ascii=False,indent=2))
Path(__file__).with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
