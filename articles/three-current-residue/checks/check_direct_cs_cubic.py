"""Exact independent 4d cubic CS trace and normalized tree Ward checks.

Python 3, standard library.  Mean circle currents, ell=2*pi.  Matrix
entries are Gaussian integers represented as pairs.  Rational source
positions and radial polynomials are evaluated with fractions.Fraction.
"""
from fractions import Fraction as F
from itertools import permutations, product
import json


# Gaussian integers, no floating arithmetic.
def add(a,b):
    return (a[0]+b[0], a[1]+b[1])

def mul(a,b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])

def neg(a):
    return (-a[0],-a[1])

def sub(a,b):
    return add(a,neg(b))

def mm(a,b):
    return tuple(tuple(add(mul(a[i][0],b[0][j]),mul(a[i][1],b[1][j]))
                       for j in (0,1)) for i in (0,1))

def comm(a,b):
    ab, ba = mm(a,b), mm(b,a)
    return tuple(tuple(sub(ab[i][j],ba[i][j]) for j in (0,1)) for i in (0,1))

def trace(a):
    return add(a[0][0],a[1][1])

def eta(n):
    # R^2 f - 2 R h - 2 e on e^(inr), after removing its phase
    return (((0,-n),(-2,0)),((-n*n,0),(0,n)))

def br(n):
    # R^3 f on e^(inr); Cartan coefficient is zero on each external leg.
    return (((0,0),(0,0)),((0,-n**3),(0,0)))

def trace3(a,b,c):
    value = trace(mm(eta(a),comm(br(b),eta(c))))
    assert value[1] == 0
    return value[0]


def polynomial_product(a,b):
    c = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j] += x*y
    return c

def radial_integral(chi):
    # Ascending polynomial coefficients. Integral chi'(t) chi(t)^2 dt on [0,1].
    assert chi[0] == 1 and sum(chi) == 0
    derivative = [k*a for k,a in enumerate(chi) if k]
    coeff = polynomial_product(derivative,polynomial_product(chi,chi))
    return sum(F(x,i+1) for i,x in enumerate(coeff))


radial_tests = [radial_integral(p) for p in ((1,-1),(1,0,-3,2),(1,0,0,-10,15,-6))]
assert radial_tests == [F(-1,3)]*3
# dz wedged with the real CS form gives -2*lambda_0*kappa.
# Dividing the three source factors (4 lambda_0 kappa ell)^-3,
# the angular integral ell, the two Cauchy factors pi^-2 and
# (hbar/i)^2 by alpha^2 leaves 1/4 times the latter CS coefficient
# in units of lambda_0*kappa. Therefore the raw trace multiplier is 1/6.
vertex_prefactor = -2*radial_tests[-1]/4
assert vertex_prefactor == F(1,6)


def cubic(m,z):
    if sum(m) != 0:
        return F(0)
    value = F(0)
    for i,j,k in permutations(range(3)):
        value += vertex_prefactor*trace3(m[i],m[j],m[k])/((z[k]-z[i])*(z[k]-z[j]))
    return value


def ward(m,z):
    # Compute normalized connected tree currents (complex rational pairs),
    # using b(e_m,e_n)=2i(m-n)e_(m+n), omega(e_m,e_n)=(in)^3 if m+n=0.
    if len(m)==2:
        return (F(0), F(-m[1]**3,z[0]-z[1]) if sum(m)==0 else F(0))
    v = (F(0),F(0))
    for j in range(1,len(m)):
        rest = tuple(k for k in range(1,len(m)) if k!=j)
        w = ward((m[0]+m[j],)+tuple(m[k] for k in rest),
                 (z[j],)+tuple(z[k] for k in rest))
        v = add(v, mul((0,F(2*(m[0]-m[j]),z[0]-z[j])),w))
    return v


def nested_four(m):
    coefficient = (1,0)
    current = m[0]
    for n in m[1:-1]:
        coefficient = mul(coefficient,(0,2*(current-n)))
        current += n
    return mul(coefficient,(0,-m[-1]**3 if current+m[-1]==0 else 0))


positions = [(-2,1,5),(-3,4,11),(1,2,7)]
comparisons = 0
samples = [(i,j,-i-j) for i,j in product(range(-4,5),repeat=2)]
# Include genuinely nonzero total Fourier momentum, whose angular integral vanishes.
samples += [(1,2,4),(-3,0,4)]
for modes in samples:
    for z in positions:
        for perm in permutations(range(3)):
            m = tuple(modes[i] for i in perm)
            zp = tuple(z[i] for i in perm)
            assert (cubic(m,zp),0)==ward(m,zp)
            comparisons += 1
m = (1,2,-3)
raw_by_k = [sum(F(trace3(m[i],m[j],m[k]),4)
                for i,j,x in permutations(range(3)) if x==k) for k in range(3)]
assert raw_by_k == [59,-22,-37]
# 1/(z12 z13) = 1/(z12 z23) - 1/(z13 z23).
a, b, c = raw_by_k
ordered = [F(2,3)*(a-b), F(2,3)*(c-a)]
assert ordered == [54,-64]
assert nested_four((1,2,1,-4)) == (0,512)
four_positions = (0,2,5,8)
four_modes = (1,2,1,-4)
four_values = {ward(tuple(four_modes[i] for i in perm),tuple(four_positions[i] for i in perm))
               for perm in permutations(range(4))}
assert len(four_values)==1
print(json.dumps({'radial_integrals':list(map(str,radial_tests)),
                  'matrix_trace_prefactor':str(vertex_prefactor),
                  'matrix_vs_ward_ordered_point_tests':comparisons,
                  'traces_over_four_grouped_by_sourced_leg':list(map(str,raw_by_k)),
                  'ordered_denominator_numerators':list(map(str,ordered)),
                  'four_current_nested_ward_residue_over_alpha_cubed':'512i',
                  'four_current_permutations':24,
                  'four_current_value_at_points_0_2_5_8':list(map(str,four_values.pop()))},indent=2))
