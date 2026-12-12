"""Exact arbitrary-function certificate excluding mixed support.

No spectral-degree ansatz and no numerical specialization are used.
The eight diagonal values are independent algebraic symbols.
"""
import json
import sympy as s
from oneway_components import delta,q,u,v
au,bu,cu,du,av,bv,cv,dv=s.symbols('au bu cu du av bv cv dv')
Ku=s.Matrix([[au,u,0,0],[0,bu,0,0],[0,0,cu,1],[0,0,1,du]])
Kv=s.Matrix([[av,v,0,0],[0,bv,0,0],[0,0,cv,1],[0,0,1,dv]])
R=delta(Ku,Kv);omega=q-1/q
F1=-au*u*v**3+au*v**2+av*u**2*v**2-av*u**2-bu*u**2*v**2+bu*u*v**3
F2=au*u*v-au*v**2+bu*u**2*v**2-bu*u*v-bv*u**2*v**2+bv*u**2
F3=au*u*v-au*v**2+bv*u**2-bv*u*v+cu*u**2*v**2-cu*u*v-cv*u**2*v**2+cv*u*v
F4=-au*u*v**2+au*v+av*u**2*v-av*u-cv*u**2*v+cv*u*v**2-du*u**2*v+du*u*v**2
F5=cu*u*v**2-cu*v-cv*u*v**2+cv*u+du*u**2*v-du*u*v**2
specs=[((1,1,2,1),-F1),((1,2,2,2),-F2),((1,3,3,2),-F3),((1,3,4,1),-F4),((3,3,4,3),F5)]
for (i,j,k,l),f in specs:
    assert s.cancel(R[4*(i-1)+j-1,4*(k-1)+l-1]-omega/v*f)==0
lhs=(u*v-1)*F1+v*(u-v)*F2+u*(v*v-1)*(v*F3-F4-u*v*F5)
rhs=v*(u-v)*(u*v-1)*(v*v-1)*(au-u*u*du)
assert s.expand(lhs-rhs)==0
ob=s.factor(R[3,12].subs({au:u*u*du,av:v*v*dv}))
assert s.cancel(ob-omega*u*(u-v))==0
fu,fv,gu,gv=s.symbols('fu fv gu gv')
U=s.zeros(4);V=s.zeros(4)
for i,j in [(0,2),(2,0)]: U[i,j]=fu; V[i,j]=fv
U[1,3]=gu;V[1,3]=gv
C=delta(U,V)
assert s.cancel(C[1,14]+omega*(u*v-1)/v*(u*fv*gu-v*fu*gv))==0
assert s.cancel(C[9,12]-omega*(u*v-1)*(fu*gv-fv*gu))==0
U=s.zeros(4);V=s.zeros(4)
for i,j in [(2,3),(3,2)]: U[i,j]=fu; V[i,j]=fv
U[0,1]=gu;V[0,1]=gv
S=delta(U,V)
assert s.cancel(S[8,7]-omega*(u*v-1)/v*(u*fu*gv-v*fv*gu))==0
out={"sympy":s.__version__,"four_distinct_components":True,"five_component_identities":True,
     "linear_combination_certificate":True,"nonzero_obstruction":str(ob),
     "assumptions":"q != 0, q^2 != 1; u,v algebraically independent",
     "invertibility_used":False,"spectral_degree_bound_used":False}
print(json.dumps(out,indent=2))
