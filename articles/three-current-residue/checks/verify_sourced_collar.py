"""Symbolic and rational checks of the sourced 4D rank-one collar.
Run with Python and SymPy. All algebra is exact.
"""
import json
import sympy as S

r, v = S.symbols("r v")
a,b,s,gam,d,rho = [S.Function(n)(r,v) for n in ("a","b","s","gamma","d","rho")]
R=lambda u: S.diff(u,r)
D=lambda u: S.diff(u,v)
H=S.diag(1,-1)
e=S.Matrix([[0,1],[0,0]])
f=e.T
B=S.Matrix([[a,1],[b,-a]])
C=S.Matrix([[gam,s],[d,-gam]])
g=S.eye(2)+rho*f
transform=lambda u, u0, diff: (u0.inv()*u*u0+u0.inv()*u0.applyfunc(diff)).applyfunc(S.expand)
Bp=transform(B,g,R)
Cp=transform(C,g,D)
q=lambda A: A[1,0]+A[0,0]**2-R(A[0,0])
invariant_d=lambda A,K: K[1,0]+2*A[0,0]*K[0,0]-A[0,0]**2*K[0,1]-D(A[0,0])
def zero(expr):
    if isinstance(expr, S.MatrixBase):
        return all(S.simplify(x)==0 for x in expr)
    return S.simplify(expr)==0

assert zero(q(Bp)-q(B))
assert zero(invariant_d(Bp,Cp)-invariant_d(B,C))
assert zero((Cp[0,0]-Bp[0,0]*Cp[0,1]-R(Cp[0,1])/2)
            -(gam-a*s-R(s)/2))

# The character and polarization changes bring the potential to
# -2(2a delta(gamma)+b delta(s)) before the last primitive.
da,ds=[S.Function(n)(r,v) for n in ("delta_a","delta_s")]
dgamma=da*s+a*ds+R(ds)/2
theta=-2*(2*a*dgamma+b*ds)+2*(2*a*da*s+a**2*ds)
assert zero(theta+2*q(B)*ds+2*R(a*ds))

# Compute the flat C matrix in DS gauge.
Q=S.Function("q")(r,v)
Bds=e+Q*f
Cds=s*e+R(s)*H/2+(Q*s-R(R(s))/2)*f
flat=D(Bds)-R(Cds)-(Bds*Cds-Cds*Bds)
ward=D(Q)-s*R(Q)-2*Q*R(s)+R(R(R(s)))/2
assert zero(flat-ward*f)
assert zero(S.trace(H*(Bds*Cds-Cds*Bds)/2)+R(R(s))/2)

# Finite (not only Taylor-expanded) family, with formal independent
# variable v representing the commuting derivation D.
F=S.Function("F")(r,v)
p=R(F)
ell=R(p)/(2*p)
qf=ell**2-R(ell)
sf=D(F)/p
assert zero(D(qf)-sf*R(qf)-2*qf*R(sf)+R(R(R(sf)))/2)
# Check the exact frame without substituting roots into a matrix inverse.
S0=S.diag(S.sqrt(p), 1/S.sqrt(p))
U=S.eye(2)-ell*f
Br=transform(transform(p*e,S0,R),U,R)
Cr=transform(transform(D(F)*e,S0,D),U,D)
assert zero(Br-e-qf*f)
assert zero(Cr-sf*e-R(sf)*H/2-(qf*sf-R(R(sf))/2)*f)

# Euler derivative with respect to the virtual variation y.  Its value
# computes the coefficient of y after all derivatives were integrated by parts.
logp = S.Function("logp")(r,v)
y = S.Function("y")(r,v)
delta_l = R(y) + y*R(logp)
delta_s = D(y) - s*R(y) + y*R(s)
variation = R(delta_l)*R(s) + R(logp)*R(delta_s)
E_y = (S.diff(variation,y)-R(S.diff(variation,R(y)))
       + R(R(S.diff(variation,R(R(y)))))
       + R(D(S.diff(variation,R(D(y))))))
assert zero(E_y - (R(R(R(s))) + R(R(D(logp))) - R(R(s*R(logp)))))
assert zero((E_y - 2*R(R(R(s)))).subs(R(R(D(logp))), R(R(R(s)+s*R(logp)))))
def bracket(m,n):
    return 2*S.I*(m-n)
def cocycle(m,n):
    return (S.I*n)**3 if m+n==0 else 0
m,n,p=1,2,-3
double12=bracket(m,n)*cocycle(m+n,p)
double13=bracket(m,p)*cocycle(n,m+p)
cyclic=[bracket(i,j)*cocycle(i+j,l) for i,j,l in ((m,n,p),(n,p,m),(p,m,n))]
assert double12==54 and double13==-64 and sum(cyclic)==0

print(json.dumps({"field_and_source_covariance":"passed","potential_mod_total_derivative":"passed",
  "flatness_and_radial_cutoff":"passed","finite_frame_and_Ward_identity":"passed","on_shell_action_variation":"passed",
  "ordered_residues":[int(double12),int(double13)],"cyclic_cocycle":[int(x) for x in cyclic],
  "sympy":S.__version__},indent=2))

