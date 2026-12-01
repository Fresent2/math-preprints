"""Exact normal-transport and finite-background identities, using SymPy."""
import json
import sympy as S

t, r, z = S.symbols("sigma r z")
n = lambda u: S.Matrix([[1,0],[u,1]])
up = lambda u: n(u).T
diag = lambda u: S.diag(u,1/u)
I = S.eye(2)
def norm(M):
    return M.applyfunc(S.cancel)
def equal(M,N):
    assert norm(M-N)==S.zeros(2)

# A nontrivial rational family in all three grades.  The transformation
# has arbitrary nonzero lower boundary trace and an upper quadratic jet.
T = n(2*t)*diag(1-2*t)*up(3*t*t)
g = n(3-r*t)*diag(1+2*t)*up(t*t*(r+1))
u0 = r/5
rho = g[1,0].subs(t,0)
A = norm(-T.diff(t)*T.inv())
Ag = norm(g.inv()*A*g+g.inv()*g.diff(t))
Tg = norm(g.inv()*T*g.subs(t,0))
K = T*n(-u0)
Kg = Tg*n(-u0-rho)
equal(T.subs(t,0), I)
equal(Tg.subs(t,0), I)
equal(Tg.diff(t), -Ag*Tg)
equal(Kg, g.inv()*K)
assert A[0,1].subs(t,0)==0 and Ag[0,1].subs(t,0)==0
for frame in (K, Kg):
    assert frame[0,1].subs(t,0)==0 and frame[0,1].diff(t).subs(t,0)==0

# Compound function differentiation implements the y and z chain rules.
F = S.Function("F")(r,z)
V = S.Function("V")
y = S.Symbol("y")
p = S.diff(F,r)
s = S.diff(F,z)/p
u = S.diff(p,r)/(2*p)
q = u*u-S.diff(u,r)
UV = V(F,z)/p
LUV = S.diff(UV,z)-s*S.diff(UV,r)+S.diff(s,r)*UV
PUV = S.diff(UV,r,3)-4*q*S.diff(UV,r)-2*S.diff(q,r)*UV
v2 = S.Dummy("arg2")
partial_z = S.Subs(S.diff(V(F,v2),v2),v2,z)
assert S.simplify(LUV-partial_z/p)==0
v1 = S.Dummy("arg1")
partial_y3 = S.Subs(S.diff(V(v1,z),v1,3),v1,F)
assert S.simplify(PUV-p*p*partial_y3)==0

# Residues of the rational circle integral at epsilon=3/5. Its only
# interior poles are at zeta=0 and zeta=-1/3.
zeta = S.symbols("zeta")
eps = S.Rational(3,5)
cos_r = (zeta+1/zeta)/2
sin_r = (zeta-1/zeta)/(2*S.I)
integrand = S.cancel((eps*sin_r/(1+eps*cos_r))**2/zeta)
four_qmean = S.residue(integrand,zeta,0)+S.residue(integrand,zeta,-S.Rational(1,3))
assert four_qmean == S.Rational(1,4)
skew = S.Matrix([[0,1],[-1,0]])
H0 = S.kronecker_product(skew,skew)
Hfixed = S.kronecker_product((1+four_qmean)*skew,skew)
ratio = Hfixed.det()/H0.det()
assert ratio == S.Rational(625,256)
print(json.dumps({"normal_transport_and_dressing":"passed","proper_upper_order":"passed","fixed_four_mode_ratio":str(ratio),
   "Bol_third_order_intertwiner":"passed","transport_intertwiner":"passed",
   "sympy":S.__version__},indent=2))


