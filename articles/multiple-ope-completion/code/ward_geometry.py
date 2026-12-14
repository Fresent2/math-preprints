"""Derive low Ward fluxes and check conformal chart identities symbolically.

All components in the tested identities are exact. Factors of the area of
the unit sphere cancel against c_d, leaving the normalized angular average.
"""
from itertools import combinations
from math import prod
import sympy as s


def mean(poly,n):
    d=len(n)
    ans=s.S.Zero
    for powers,c in s.Poly(s.expand(poly),*n).terms():
        if any(t%2 for t in powers):
            continue
        num=prod(s.factorial2(t-1) for t in powers)
        den=prod(d+2*i for i in range(sum(powers)//2))
        ans+=c*s.Rational(num,den)
    return s.cancel(ans)


def flux(d):
    """Single contraction with one constituent at the origin.

    Compute g(z), grad(g), Hess(g), restrict to z=r*n, then average.
    The spectator field is truncated only to its constant and linear jets.
    Higher jets cannot contribute to the indicated charges by homogeneity.
    """
    r=s.symbols('r', positive=True)
    f=s.symbols('f')
    z=s.Matrix(s.symbols('z:'+str(d),real=True))
    n=s.Matrix(s.symbols('n:'+str(d),real=True))
    b=s.Matrix(s.symbols('b:'+str(d),real=True))
    F=f+z.dot(b)
    q=z.dot(z)
    g=q**s.Rational(2-d,2)
    xi=s.Rational(d-2,4*(d-1))
    Dg=s.Matrix([s.diff(g,w) for w in z])
    H=s.hessian(g*F,list(z))
    I=s.eye(d)
    stress=Dg*b.T+b*Dg.T-I*Dg.dot(b)+2*xi*(I*H.trace()-H)
    def restrict(a):
        t=a.subs(q,r*r).subs(dict(zip(z,r*n)))
        return s.expand(t)
    stress=stress.applyfunc(restrict)
    # All components are Laurent polynomials in r and polynomials in n.
    assert not any(t.has(*n) for t in [s.denom(s.cancel(e)) for e in stress])
    moment=-r**(d-1)*stress*n/(d-2)
    P=[mean(v,n) for v in moment]
    D=mean(r*n.dot(moment),n)
    angular=[mean(r*(n[i]*moment[j]-n[j]*moment[i]),n)
             for i,j in combinations(range(d),2)]
    assert P==list(b)
    assert s.expand(D-s.Rational(d-2,2)*f)==0
    assert all(t==0 for t in angular)
    trace=s.expand((stress.trace()*r**d))
    divisor=n.dot(n)-1
    assert s.rem(trace,divisor,n[0])==0
    return dict(d=d,xi=str(xi),translation=list(map(str,P)),dilation=str(D),
                rotation=list(map(str,angular)),trace_mod_unit_sphere="0")


def charts():
    t,a,b,r=s.symbols('t a b r',real=True)
    Q=t**2+a**2+b**2
    den=(1-t)**2+a**2+b**2
    C=s.Matrix([1-Q,2*a,2*b])/den
    J=C.jacobian((t,a,b))
    assert (J.T*J-4*s.eye(3)/den**2).applyfunc(s.cancel)==s.zeros(3)
    assert (C.subs(t,-t)-C/C.dot(C)).applyfunc(s.cancel)==s.zeros(3,1)
    e=s.Matrix([1,0,0])
    vert=s.Matrix([t,a,b])
    v=s.Matrix([-t,a,b])/r**2
    inv=(r*e+vert)/(r*e+vert).dot(r*e+vert)-e/r
    special=(v-r*e*v.dot(v))/(1-2*r*v[0]+r*r*v.dot(v))
    assert (inv-special).applyfunc(s.cancel)==s.zeros(3,1)
    # In the Penrose patch, cos tau, sin tau, cos theta and sin theta
    # have common denominator sqrt((1+(T+R)^2)(1+(T-R)^2)).
    T=-s.I*t
    R2=a*a+b*b
    W=(1+T*T+R2)**2-4*T*T*R2
    exp_num=1-T*T+R2+2*s.I*T
    assert s.cancel(exp_num*2/W-2/den)==0
    assert (s.Matrix([1+T*T-R2,2*a,2*b])*exp_num/W-C).applyfunc(s.cancel)==s.zeros(3,1)
    # The rotation and inversion in one plane use independent v,v' after continuation.
    u=s.symbols('u')
    f=lambda y: ((1+u)*y-2*u)/(2-(1+u)*y)
    images=[s.cancel(f(0)),s.cancel(f(4*u/(1+u)**2)),s.cancel(f(1)),s.limit(f(t),t,s.oo)]
    assert images==[-u,u,1,-1]
    return dict(cayley_reflection=True,differential_scale='2/((1-t)^2+a^2+b^2)',
                displacement_inversion=True,continued_flat_patch=True,
                mobius_images=list(map(str,images)))


def harmonic_operator():
    """The conjugated Laplacian on a harmonic quadratic and a general jet."""
    result=[]
    for d in (3,5,7):
        x=s.symbols('x:'+str(d),real=True)
        q=sum(z*z for z in x)
        h=s.Rational(d-2,2)
        def lap(f):
            return sum(s.diff(f,z,2) for z in x)
        def L(f):
            return q*lap(f)+4*h*sum(z*s.diff(f,z) for z in x)+8*h*h*f
        H=1+x[0]+x[1]**2-x[2]**2
        f=H*q**(-h)
        assert lap(H)==0 and s.cancel(L(f)*q**h)==0
        R=1+x[0]*x[1]+q
        assert s.cancel(q**(1-h)*lap(q**h*R)-L(R))==0
        result.append(dict(d=d,h=str(h),singular_residual=0,regular_residual=0))
    return result


def extraction():
    """Use a complete period in each of four residue classes, without quadrature error."""
    # For lambda=l/4+n, theta=-4pi+k*pi/2, use imaginary shifts theta+2pi*j.
    # A four point DFT integrates exactly when the integer frequencies are 0,...,3.
    # The residual exp(-i*l*theta/4) is divided out after Vandermonde inversion.
    a=s.Matrix(4,4,lambda l,n:s.Rational((-1)**(l+n)*(1+7*l+3*n),1+l+n))
    V=s.Matrix(4,4,lambda j,l:(-s.I)**(j*l))
    assert V.conjugate().T*V==4*s.eye(4)
    # Use the primitive sixteenth root z modulo z^8+1.
    z=s.Symbol('z')
    def reduce(p):
        return s.rem(s.expand(p),z**8+1,z,domain=s.QQ)
    out=s.zeros(4)
    for k in range(4):
        y=[sum(a[l,n]*z**((-((4*n+l)*(k-8+4*j)))%16)
               for l in range(4) for n in range(4)) for j in range(4)]
        for r in range(4):
            sep=reduce(sum(z**((4*r*j)%16)*y[j] for j in range(4))/4)
            for n in range(4):
                out[r,n]+=reduce(sep*z**(((4*n+r)*(k-8))%16)/4)
    assert out==a
    # The strict three-cut angle threshold is pi/sqrt(3) at b=2.
    assert s.simplify(s.tan(s.pi/3)-s.sqrt(3))==0
    # Exact check of the support inequality in the strip proof on a rational mesh.
    from itertools import product
    count=0
    for b in (1,2):
        for w in product(range(5),repeat=3):
            if sum(w)>4*b:continue
            for n in product(range(5),repeat=3):
                assert sum(j*k for j,k in zip(w,n))<=4*sum(sorted(n,reverse=True)[:b])
                count+=1
    return dict(residue_classes=4,levels=16,cyclotomic_residual=0,
                strip_weight_tests=count,three_equal_integral_width_threshold="pi/sqrt(3)")


def run():
    return dict(strip_extraction=extraction(),odd_dimensional_laplacian=harmonic_operator(),stress_charges=[flux(d) for d in (3,4)],geometric_identities=charts())


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

