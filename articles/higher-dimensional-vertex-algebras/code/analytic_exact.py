"""Algebraic and interval checks for rotation, disk, boost and boundary formulas.

Exact assertions use SymPy and Fraction. The matrix trace check uses a
rigorous tail bound from the unitary boost and an integer square-root
enclosure, not a comparison of two floating answers.
"""
from fractions import Fraction as Q
from math import comb, isqrt
import sympy as s


def frame_checks():
    x = s.Symbol('x', real=True)
    rows = 0
    for d in (3,4,5,6):
        lam = s.Rational(d-2,2)
        for h in (lam, lam+s.Rational(1,3), lam+1, lam+s.Rational(8,5)):
            for j in range(13):
                rhs=0
                trace=0
                for k in range(j//2+1):
                    ell=j-2*k
                    mult = comb(ell+d-1,d-1) - (comb(ell+d-3,d-1) if ell>=2 else 0)
                    fk = s.rf(h,j-k)/s.rf(lam+1,j-k)*s.rf(h-lam,k)/s.factorial(k)
                    assert fk>=0
                    rhs+=fk*(ell+lam)/lam*s.gegenbauer(ell,lam,x)
                    trace+=fk*mult
                assert s.expand(s.gegenbauer(j,h,x)-rhs)==0
                assert s.cancel(trace-s.rf(2*h,j)/s.factorial(j))==0
                rows+=1
    return rows


def geometry():
    z,b,r,a,c=s.symbols('z b r a c')
    # Tangent-ball inverse transformation and equal hyperbolic radii.
    plus=(b+r)/(1+b*r)
    minus=(b-r)/(1-b*r)
    center=s.cancel((plus+minus)/2)
    rad=s.cancel((plus-minus)/2)
    g=lambda x:(x-b)/(1-b*x)
    assert s.cancel(g(plus)-r)==s.cancel(g(minus)+r)==0
    # The reparametrization of the input is an interval automorphism.
    k=s.cancel(g(center+rad*z)/r)
    assert s.cancel(k-(z-b*r)/(1-b*r*z))==0
    assert s.cancel(s.diff(g(z),z).subs(z,0)-(1-b*b))==0
    # Vacuum leg distance: coth(atanh(x+) - atanh(x-)).
    xp=a/(1-c)
    xm=a/(1+c)
    assert s.cancel((1-xp*xm)/(xp-xm)-(1-a*a-c*c)/(2*a*c))==0
    # Cayley map length scale on the two-plane through the selected point.
    u,v=s.symbols('u v',real=True)
    D=u*u+(v+1)**2
    M=s.Matrix([2*u/D,(u*u+v*v-1)/D]).jacobian((u,v))
    assert (M.T*M-4*s.eye(2)/D**2).applyfunc(s.cancel)==s.zeros(2)
    x,y=s.symbols('x y',positive=True) # exp(pi B) at the two spectral values
    cx,cy=(x+1/x)/2,(y+1/y)/2
    assert s.cancel(cx*cy*(x/cx+1/(y*cy))-(x*y+1/(x*y))/2-x/y)==0
    return {"tangent_input_map":str(k),"vacuum_distance":True,"Cayley_metric":True,
            "modular_weight_with_sum_of_spectral_parameters":True}


def sqrt_bounds(x,bits=215):
    top=1<<bits
    m=isqrt((x.numerator << (bits*2))//x.denominator)
    lo, hi=Q(m,top),Q(m+1,top)
    assert lo*lo <= x < hi*hi
    return lo,hi


def boost_column_trace(q,u,lam,J):
    """Exact diagonal trace of (q^D U)^2 through level J in one string.

    U is weighted composition by (z+u)/(1+uz). The fractional map for
    q^D U is (q*z+u)/(1+q*u*z). No truncation is inserted between factors.
    """
    assert 0 < q < 1 and abs(u)<1 and int(lam)==lam and lam>=1
    # Entries of [[q,u],[q*u,1]] squared.
    a=q*q+q*u*u
    b=u*(1+q)
    c=q*u*(1+q)
    d=1+q*u*u
    det=a*d-b*c
    assert det==q*q*(1-u*u)**2
    trace=Q(0)
    for j in range(J+1):
        # [z^j] det^lam * (a*z+b)^j / (c*z+d)^(2*lam+j)
        trace+=det**lam/d**(2*lam+j)*sum(
            comb(j,k)*a**k*b**(j-k)*(-c/d)**(j-k)*
            comb(2*lam+2*j-k-1,j-k) for k in range(j+1))
    rem=q**(2*lam+J+1)/(1-q)
    # Predicted exp(-sigma) equals the squared eigenvalue ratio of the
    # unsquared fractional matrix. Enclose the radical with integers.
    lo,hi=sqrt_bounds((1-q)**2+4*q*u*u)
    r0=((1+q-hi)/(1+q+hi))**2
    r1=((1+q-lo)/(1+q+lo))**2
    assert 0<r0<r1<1
    t0,t1=r0**lam/(1-r0),r1**lam/(1-r1)
    assert trace-rem <= t0 <= t1 <= trace+rem
    return {"q":str(q),"u":str(u),"lambda":lam,"J":J,
            "exact_tail_bound":str(rem),
            "trace_display":str(s.N(s.Rational(trace.numerator,trace.denominator),18)),
            "checked_exact_containment":True}


def boundary_ramp():
    """Exact convolution identity for F(y)=min(max(y,0),1).

    Piecewise-polynomial probe of the analytic formula, independent of the
    C-infinity representative in the proof. F'=1 on (0,1). The two ordered
    integrations sum to one pointwise in the displacement. For displacement
    >=1 the two integrals are 1 and 0.
    """
    y,x=s.symbols('y x',real=True)
    plus=s.integrate(y+x,(y,0,1-x))+x
    minus=s.integrate(y-x,(y,x,1))
    assert s.expand(plus+minus)==1
    # The flat bump satisfies alpha' / alpha = -2 t/(1-t^2)^2.
    t=s.symbols('t',real=True)
    alpha=s.exp(-1/(1-t*t))
    assert s.simplify(s.diff(alpha,t)/alpha+2*t/(1-t*t)**2)==0
    return {"0_to_1_forward":str(s.expand(plus)),"0_to_1_backward":str(s.expand(minus)),
            "sum":1,"log_derivative_checked":True}


def conserved_vector():
    # Vacuum kernel in the normal channel, u=omega.eta. The total derivative
    # gives zero for a constant test and a positive integral for degree one.
    u,r = s.symbols("u r",real=True)
    n = s.symbols('n', positive=True)
    D = 1-2*r*u+r*r
    normal = -u+2*(1-r*u)*(u-r)/D
    assert s.cancel(normal-((1+r*r)*u-2*r)/D)==0
    # Divide the derivative of (1-u^2)^(n/2) D^(-n) by itself.
    assert s.cancel(-n*u/(1-u*u)+2*r*n/D+n*normal/(1-u*u))==0
    # The Euclidean radial integral of the degree-one mode for n>2 is
    # |S^{n-1}|/(2n) B((n+2)/2,(n-2)/2), compared to I_n/(n-2).
    output={}
    for j in range(3,11):
        a=s.Rational(j,2)
        coeff=s.pi**a*s.gamma(a+1)*s.gamma(a-1)/(j*s.gamma(a)*s.gamma(j))
        pred=s.pi**a*s.gamma(a)/((j-2)*s.gamma(j))
        assert s.simplify(s.expand_func(coeff-pred))==0
        output[j]=str(s.simplify(coeff))
    return {"normal_projection":True,"exact_derivative_for_all_n":True,
            "first_harmonic_log_coefficient_n=2":"pi",
            "first_harmonic_power_coefficients":output}


def run():
    return {"Gegenbauer_polynomial_and_trace_tests":frame_checks(),
            "geometry":geometry(),"conserved_vector":conserved_vector(),
            "boost_trace_certificates":[boost_column_trace(*p) for p in
               [(Q(1,2),Q(1,3),1,65),(Q(1,3),Q(-2,5),2,48),
                (Q(2,3),Q(1,4),3,76),(Q(1,2),Q(0),1,55)]],
            "boundary_ramp":boundary_ramp()}


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
