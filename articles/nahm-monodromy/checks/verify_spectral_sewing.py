"""Check energy derivatives of matched Hill monodromies; Python 3.9+ standard library."""
import json
from math import cos, pi, sin


def bessel_i0_twice(a):
    # I_0(2a) = sum a^(2j)/(j!)^2.
    total = term = 1.0
    for j in range(1, 80):
        term *= (a / j) ** 2
        total += term
        if term < 1e-18:
            break
    return total


def transport(a, steps=8192):
    """Integrate Y'=BY and Z'=BZ-fY, where Z=partial_energy Y at energy zero."""
    def system(r, w):
        q = -a*cos(r) + a*a*sin(r)**2
        b11, b12, b21, b22, z11, z12, z21, z22 = w
        return (b21, b22, q*b11, q*b12,
                z21, z22, q*z11-b11, q*z12-b12)
    def add(v, increment, h):
        return [x+h*y for x, y in zip(v, increment)]
    w = [1., 0., 0., 1., 0., 0., 0., 0.]
    h = 2*pi / steps
    for k in range(steps):
        r = k*h
        k1 = system(r,w)
        k2 = system(r+h/2,add(w,k1,h/2))
        k3 = system(r+h/2,add(w,k2,h/2))
        k4 = system(r+h,add(w,k3,h))
        w = [x + h*(u+2*v+2*y+z)/6 for x,u,v,y,z in zip(w,k1,k2,k3,k4)]
    y11,y12,y21,y22,z11,_,_,z22 = w
    return y11+y22, y11*y22-y12*y21, z11+z22


def main():
    rows = []
    for a in (0., 0.1, 0.5, 1.0):
        trace, determinant, derivative = transport(a)
        expected = -(2*pi*bessel_i0_twice(a))**2
        assert abs(trace - 2) < 1e-8 and abs(determinant - 1) < 1e-8
        assert abs(derivative - expected) < 1e-7
        if a:
            assert derivative < -(2*pi)**2
        rows.append(dict(a=a, potential_average=a*a/2, trace_at_zero=trace,
                         determinant=determinant, energy_derivative_ode=derivative,
                         energy_derivative_bessel=expected, absolute_discrepancy=abs(derivative-expected)))
    print(json.dumps(dict(energy_sign="(-d^2 + q)y = energy*y", checks=rows,
                          status="all numerical assertions passed"), indent=2))


if __name__ == "__main__":
    main()
