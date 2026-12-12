"""One decisive corner check: nonsemisimple bulk and repeated boundary roots.

Uses the original unbraided R_q definition, independently of the braided
component engine. Tests q=i, beta=gamma=2i, rho=sigma=i, N=4,
with both fixed-point regions present and the central-cut stabilizer.
"""
import sympy as s
import json
u,v=s.symbols('u v',nonzero=True)
n=4;q=s.I;I=s.eye(n)
def E(i,j):
 A=s.zeros(n);A[i,j]=1;return A
P=s.zeros(n*n)
for i in range(n):
 for j in range(n):P[j*n+i,i*n+j]=1
def Rq(t):
 X=s.zeros(n*n)
 for i in range(n):
  for j in range(n):X+=(t if i==j else 1)*s.kronecker_product(E(i,i),E(j,j))
 for i in range(n):
  for j in range(i+1,n):X+=(t-1/t)*s.kronecker_product(E(i,j),E(j,i))
 return X
T=P*Rq(q)
R=lambda z:(Rq(q)-z*P*Rq(1/q)*P)/(q-z/q)
L=lambda z:(2*s.I*z*z+2*s.I*z)/(z*z-1)
D=lambda z:(2*s.I+2*s.I*z)/(z*z-1)
K=lambda z:s.Matrix([[L(z)+s.I*z,0,0,0],[0,L(z),0,1],[0,0,D(z)+s.I,0],[0,1,0,D(z)]])
KU=K(u);KV=K(v)
res=(P*R(u/v)*P)*s.kronecker_product(KU,I)*R(u*v)*s.kronecker_product(I,KV)-s.kronecker_product(I,KV)*(P*R(u*v)*P)*s.kronecker_product(KU,I)*R(u/v)
assert all(s.cancel(e)==0 for e in res)
assert not s.cancel(KU.det())==0
Z=lambda z:s.Matrix([[0,1,0,0],[0,0,1,0],[0,0,0,1],[z,0,0,0]])
central=s.simplify(Z(1/u).inv()**2*KU*Z(u)**2/u-KU)
assert all(s.cancel(e)==0 for e in central)
# Explicitly establish that the bulk Hecke matrix is not semisimple here.
J=T-q*s.eye(n*n)
assert J!=s.zeros(n*n)
assert J*J==s.zeros(n*n)
G=KU.applyfunc(lambda e:s.limit(e,u,0))
delta=-2*s.I
assert G**3-delta*G**2-G==s.zeros(n)
JG=G.extract([1,3],[1,3])+s.I*s.eye(2)
assert JG!=s.zeros(2)
assert JG*JG==s.zeros(2)
out={'q':'i','N':n,'beta':'2i','gamma':'2i','rho':'i','sigma':'i',
 'original_unbraided_full_256_entries':True,
 'determinant':str(s.factor(KU.det())),
 'central_cut_fixed_point':True,'bulk_Hecke_nonsemisimple':True,
 'boundary_cubic_identity':True,'boundary_seed_nonsemisimple':True,
 'purpose':'Concrete corner combining q^2=-1, both repeated boundary roots, and a nontrivial quotient stabilizer; not a replacement for the general proof.'}
print(json.dumps(out,indent=2))
