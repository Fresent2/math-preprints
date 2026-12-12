"""Exact local certificates for the arbitrary-N two-way classification.

The arbitrary-N reduction is proved in twoway_audit.md: every tensor input
stays in the union of at most two matching orbits. All local residuals are
computed here with symbolic q,u,v and unrestricted branch parameters.
"""
import json
import sympy as s
from oneway_components import delta, T, q,u,v
omega=q-1/q
beta,gamma,B,C,t,rho,sigma,eu,ev=s.symbols('beta gamma B C t rho sigma eu ev')
L=lambda z,b=beta,c=gamma:(b*z*z+c*z)/(z*z-1)
R=lambda z,b=beta,c=gamma:(b+c*z)/(z*z-1)
def entry(M,ix,n):
    i,j,k,l=ix
    return M[(i-1)*n+j-1,(k-1)*n+l-1]
def zero(e):
    return s.cancel(e)==0

# Arbitrary-function N2 necessity, not a spectral-degree ansatz.
au,du,av,dv=s.symbols('au du av dv')
D=delta(s.Matrix([[au,1],[1,du]]),s.Matrix([[av,1],[1,dv]]))
F=au*u*v*v-au*v-av*u*v*v+av*u+du*u*u*v-du*u*v*v
G=au*u-au*v+du*u*u*v-du*u-dv*u*v*v+dv*u
assert zero(entry(D,(1,1,2,1),2)-omega/v*F)
assert zero(entry(D,(1,2,2,2),2)+omega/v*G)
assert s.expand(F-G-u*(v*v-1)*(au-du-av+dv))==0
pair=delta(s.Matrix([[L(u),1],[1,R(u)]]),s.Matrix([[L(v),1],[1,R(v)]]))
assert all(zero(e) for e in pair)

# N4 nested-pair necessity: all effective diagonal constants coincide.
U=s.Matrix([[L(u),0,0,1],[0,L(u,B,C),t,0],[0,t,R(u,B,C),0],[1,0,0,R(u)]])
V=U.xreplace({u:v});D=delta(U,V)
want=omega*u*(u-v)*(u*v-1)/(v*(u*u-1)*(v*v-1))*((B-beta)*(u+v)+(C-gamma)*(u*v+1))
assert zero(entry(D,(1,2,2,4),4)-want)
Dcommon=D.subs({B:beta,C:gamma})
assert zero(entry(Dcommon,(1,2,2,1),4)-omega*u*(u-v)*(t*t-1))
nonzero_common={}
for i in range(16):
    for j in range(16):
        e=s.factor(Dcommon[i,j])
        if e!=0:
            key=(i//4+1,i%4+1,j//4+1,j%4+1)
            nonzero_common[key]=e
expected={
 (1,2,2,1):omega*u*(u-v)*(t*t-1),
 (1,3,3,1):omega*u*(u-v)*(t*t-1),
 (2,1,1,2):-omega*u*(u-v)*(t*t-1),
 (3,1,1,3):-omega*u*(u-v)*(t*t-1),
 (2,4,4,2):-omega*(u-v)*(t*t-1)/v,
 (3,4,4,3):-omega*(u-v)*(t*t-1)/v,
 (4,2,2,4):omega*(u-v)*(t*t-1)/v,
 (4,3,3,4):omega*(u-v)*(t*t-1)/v,
}
assert set(nonzero_common)==set(expected)
assert all(zero(nonzero_common[k]-expected[k]) for k in expected)

# N3 fixed-point necessity and entire residual modulo the scalar constraint.
fixed_results=[]
for name,pair_ix,k,lin_ix,lin_target,fun,constraint,quad_ix,quad_value in [
 ('prefix',(1,2),0,(1,2,3,1),omega*(u*v-1)*(eu-L(u)-u/v*(ev-L(v))),
  lambda z:L(z)+rho*z,rho*rho-gamma*rho-1,(1,2,2,1),omega*u*(u-v)*(gamma*rho-rho*rho+1)),
 ('middle',(0,2),1,(1,2,2,3),-omega*u*(u*v-1)/v*(eu-R(u)-ev+R(v)),
  lambda z:R(z)+rho,rho*rho-beta*rho-1,(1,2,2,1),-omega*u*(u-v)*(beta*rho-rho*rho+1)),
 ('suffix',(0,1),2,(1,3,3,2),-omega*u*(u*v-1)/v*(eu-R(u)-v/u*(ev-R(v))),
  lambda z:R(z)+rho/z,rho*rho+gamma*rho-1,(1,3,3,1),omega*(u-v)*(gamma*rho+rho*rho-1)/v)
]:
    U=s.zeros(3);V=s.zeros(3);i,j=pair_ix
    U[i,i]=L(u);V[i,i]=L(v);U[j,j]=R(u);V[j,j]=R(v)
    U[i,j]=U[j,i]=V[i,j]=V[j,i]=1
    U[k,k]=eu;V[k,k]=ev
    D=delta(U,V)
    assert zero(entry(D,lin_ix,3)-lin_target)
    E=D.subs({eu:fun(u),ev:fun(v)})
    assert zero(entry(E,quad_ix,3)-quad_value)
    count=0
    for e in E:
        num=s.fraction(s.cancel(e))[0]
        assert s.rem(num,constraint,rho)==0
        if num!=0:count+=1
    fixed_results.append({'position':name,'linear_identity':True,'scalar_constraint':str(constraint),'all_81_entries_checked':True,'nonzero_before_scalar_constraint':count})

# Prefix/middle compatibility and cyclic transport of suffix.
sub={beta:rho-1/rho,gamma:sigma-1/sigma}
Eprefix=(L(u)+sigma*u).subs(sub)
Emiddle=(R(u)+rho).subs(sub)
expected_ratio=u*(sigma*u+rho)/(rho*u+sigma)
assert zero(Eprefix/Emiddle-expected_ratio)
assert zero(u*u*R(u)-L(u)-gamma*u)
assert s.expand((gamma+rho)**2-gamma*(gamma+rho)-1-(rho*rho+gamma*rho-1))==0

# Exact map to RV (3.9); no division by beta/gamma/lambda^2-1/mu^2-1.
lam,mu=s.symbols('lambda mu',nonzero=True)
rvF=(u-1/u)/((1/(lam*mu)+1/u)*(lam-mu*u))
bg={beta:1/lam-lam,gamma:mu-1/mu}
assert zero(-1/rvF-lam-L(u).subs(bg))
assert zero(-1/rvF-1/lam-R(u).subs(bg))
assert zero(-1/rvF-(R(u).subs(bg)+1/lam))
assert zero(-1/rvF-lam+mu*u-(L(u).subs(bg)+mu*u))

# Constant Type-1 seed in RV (3.25), checked on every closed orbit type.
delta_lam=lam-1/lam
constant_blocks=[
 ('pair',s.Matrix([[0,1],[1,delta_lam]]),s.zeros(2)),
 ('two_pairs',s.Matrix([[0,0,0,1],[0,0,1,0],[0,1,delta_lam,0],[1,0,0,delta_lam]]),s.zeros(4)),
 ('prefix_pair',s.Matrix([[0,0,0],[0,0,1],[0,1,delta_lam]]),s.diag(1,0,0)),
 ('middle_pair',s.Matrix([[0,0,1],[0,lam,0],[1,0,delta_lam]]),s.zeros(3)),
 ('prefix_middle',s.diag(0,lam),s.diag(1,0)),
 ('two_prefix',s.zeros(2),s.eye(2)),
 ('two_middle',s.eye(2)*lam,s.zeros(2))]
for name,G,Q in constant_blocks:
    n=G.rows;M=s.kronecker_product(s.eye(n),G);tt=T(n)
    assert all(zero(e) for e in tt*M*tt*M-M*tt*M*tt)
    assert all(zero(e) for e in Q-s.eye(n)-delta_lam*G+G*G)
    assert all(zero(e) for e in G*Q)
    assert Q*Q==Q

out={'sympy':s.__version__,'assumptions':'q !=0, q^2 !=1; algebraically independent u,v',
     'N2_arbitrary_function_certificate':True,'N2_full_residual':True,
     'N4_parameter_rigidity_certificate':True,'N4_complete_eight_entry_residual_table':True,
     'fixed_point_certificates':fixed_results,'prefix_middle_ratio':True,'suffix_cyclic_gauge':True,
     'RV_3_9_exact_parameter_map':True,'RV_3_25_constant_seed_all_orbit_blocks':True,'RV_3_25_polynomial_projector_identity':True,'special_parameter_divisions_used':False,
     'general_N_proof':'Closed union of the matching orbits of each input tensor has at most four vertices; see twoway_audit.md.'}
print(json.dumps(out,indent=2))
