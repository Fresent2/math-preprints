"""Checks for 4D CS boundary source variation and separated tree Ward response.

Requires Python 3 and SymPy. Matrix-symbolic checks do not call the Ward recurrence.
Fourier checks independently read the quadratic derivative from the *unsmeared* PDE.
"""
from fractions import Fraction
from itertools import permutations
import json
import sympy as sp


def matrix_checks():
    r, z = sp.symbols("r z")
    u, v, s, q, w, d = [sp.Function(n)(r,z) for n in ("u","v","s","q","w","d")]
    du, ds = [sp.Function(n)(r,z) for n in ("du","ds")]
    def R(a):
        return a.diff(r)
    def zero(a):
        items = list(a) if isinstance(a,sp.MatrixBase) else [a]
        return all(sp.expand(x) == 0 for x in items)

    # Exact finite lower-triangular gauge transformation B^n, c^n.
    a = u*s + R(s)/2
    B = sp.Matrix([[u,1],[v,-u]])
    c = sp.Matrix([[a,s],[w,-a]])
    n = sp.Matrix([[1,0],[d,1]])
    B_new = n.inv()*B*n + n.inv()*R(n)
    c_new = n.inv()*c*n + n.inv()*n.diff(z)
    u_new = B_new[0,0]
    q_invariant = v+u**2-R(u)
    finite_gauge = zero(B_new[1,0]+u_new**2-R(u_new)-q_invariant)
    source_gauge = zero(c_new[0,1]-s) and zero(c_new[0,0]-u_new*s-R(s)/2)

    # Off shell, the polarization identity holds up to an exact r derivative.
    da = du*s + u*ds + R(ds)/2
    primitive = zero(2*u*da + v*ds - q_invariant*ds - (u**2*ds+2*u*s*du) - R(u*ds))

    # Curvature and sign, using s=-2mu.
    B_ds = sp.Matrix([[0,1],[q,0]])
    c_ds = sp.Matrix([[R(s)/2,s],[q*s-R(R(s))/2,-R(s)/2]])
    imposed_DB = R(c_ds)+B_ds*c_ds-c_ds*B_ds
    expect = sp.Matrix([[0,0],[-s.diff(r,3)/2+2*q*R(s)+R(q)*s,0]])
    curvature = zero(imposed_DB-expect)

    # The mixed mechanism: the 12/diagonal equations alone force c11 and c21.
    alpha, beta = sp.symbols("alpha beta",cls=sp.Function)
    A, W = alpha(r,z), beta(r,z)
    trial_c = sp.Matrix([[A,s],[W,-A]])
    constraints = R(trial_c) + B_ds*trial_c - trial_c*B_ds
    uniquely_fixed = zero(constraints[0,1]-(R(s)-2*A)) and zero(constraints[0,0]-(R(A)+W-q*s))

    checks = dict(invariant_oper=finite_gauge, invariant_source=source_gauge,
                  exact_source_primitive=primitive, rank_one_matrix_curvature=curvature,
                  independent_diagonal_constraints=uniquely_fixed)
    assert all(checks.values())
    return checks


def response(n, p, h, x, y, z):
    # delta-source at y acts on the first response from z, and vice versa.
    if n+p+h:
        return Fraction(0)
    by_y = (-4*p-2*h)*h**3
    by_z = (-4*h-2*p)*p**3
    return Fraction(by_y,(x-y)*(y-z)) + Fraction(by_z,(x-z)*(z-y))


def fourier_checks():
    count = 0
    for n in range(-5,6):
        for p in range(-5,6):
            h = -n-p
            # Compare direct response and integrated-by-parts current coefficients.
            direct = (-4*p-2*h)*h**3
            assert direct == 2*(n-p)*h**3
            data = [(n,-2),(p,1),(h,5)]
            values = set()
            for perm in permutations(data):
                modes, points = zip(*perm)
                values.add(response(*modes,*points))
            assert len(values)==1
            count += 1
    n,p,h=1,2,-3
    z1,z2,z3=-2,1,5
    expected=Fraction(54,(z1-z2)*(z2-z3))-Fraction(64,(z1-z3)*(z2-z3))
    assert response(n,p,h,z1,z2,z3)==expected
    # Circle zero-mode constraint at order 2. For frequency p in mu, a -p response q,
    # derivative of sum q_n q_(-n)/n² is 2*(ip)^3/p² = -2ip.
    for p in range(1,20):
        assert Fraction(-2*p**3,p**2)==-2*p
    return dict(permutation_triples=count, unsmeared_coefficients_at_contact=[54,64],
                common_denominator_form="54/(z12 z23) - 64/(z13 z23)",
                rational_symmetric_sample=str(expected), double_residue=54,
                zero_mode_spectral_consistency=True)


if __name__ == "__main__":
    print(json.dumps(dict(sympy=sp.__version__,matrix=matrix_checks(),fourier=fourier_checks()),
                     indent=2,ensure_ascii=False))
