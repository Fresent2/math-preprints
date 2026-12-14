"""Numerical probes, explicitly separate from the exact certificates.

The Fourier, modular and angular integrals below are diagnostics. They are
not used to deduce any statement with an infinite cutoff.
"""
from math import pi, sqrt, exp, tanh, cosh, acosh, atan, tan, log, gamma
from cmath import exp as cexp
from scipy.integrate import quad


def compact_flux(epsilon, L=3.0):
    """Check the sign and limit of the high-energy boundary flux.

    Use a piecewise linear F rising from 0 to 1 on [L,L+1]. Its damped
    time transform is e^(-L*z)(1-e^(-z))/z^2. Factor out a spatial
    norm integral of one. The time test is exactly t exp(-1/(1-t^2)).
    """
    a=epsilon/2
    def transformed(theta):
        t=a*tan(theta)
        if abs(t)>=1:
            return 0.0
        u=1-t*t
        alpha=exp(-1/u)
        z=complex(a,t)
        filt=abs(cexp(-L*z)*(1-cexp(-z))/z)**2
        return -2*alpha*(1-2*t*t/u**2)*filt
    bound=atan(1/a)
    breaks=[atan(t/a) for t in (0.02,0.2,0.5,0.75,0.95)]
    val,err=quad(transformed,0,bound,points=breaks,epsabs=3e-11,limit=500)
    val*=2
    expected=-2*pi/exp(1.0)
    assert val<0
    return {"epsilon":epsilon,"flux":val,"estimated_abs_quadrature_error":2*err,
            "predicted_limit":expected,"ratio":val/expected}


def split_integral(h, s=0.7, d=4):
    """Long scalar. Integrate the exact character after extracting
    exp(-2*s*h)/sqrt(h). Work in x=t sqrt(h) for the saddle.
    """
    def value(x):
        t=x/sqrt(h)
        sig=4*acosh(cosh(s/2)*cosh(t/2))
        return exp(-h*(sig-2*s))/(pi*cosh(t/2)*(1-exp(-sig))**d)
    val,err=quad(value,0,60,points=[1,2,4,8,16,30],epsabs=2e-10,limit=250)
    expected=sqrt(tanh(s/2)/(2*pi))/(1-exp(-2*s))**d
    return {"h":h,"s":s,"d":d,"scaled_integral":val,
            "quadrature_error_excluding_tail":err,"predicted_limit":expected,
            "ratio":val/expected}


def equal_time(d,h,t):
    """Constant angular smearing. Numerical norm per unit test L2 norm.
    Integration over half-angle resolves the kernel at separation O(t).
    """
    n=d-1
    area=2*pi**(n/2)/gamma(n/2)
    r=exp(-t)
    def kernel(theta):
        from math import sin
        return (r**h)*sin(theta)**(n-1)/((1-r)**2+4*r*sin(theta/2)**2)**h
    nodes=sorted({k*t for k in (0.1,1,10,100,1000) if k*t<pi})
    result,_=quad(kernel,0,pi,points=nodes,epsabs=1e-10,limit=350)
    result*=area
    expected=area*log(1/t) if 2*h==n else pi**(n/2)*gamma(h-n/2)/gamma(h)*t**(n-2*h)
    return {"d":d,"h":h,"t":t,"value":result,"leading":expected,"ratio":result/expected}


def run():
    flux=[compact_flux(10.0**(-k)) for k in range(1,7)]
    split=[split_integral(h) for h in (3,8,32,128,512,2048)]
    angles=[equal_time(d,h,t) for d,h in ((3,1),(3,1.5),(4,2)) for t in (1e-2,1e-4,1e-6)]
    # Gross regression checks only. Quadrature error reports are not interval bounds.
    assert abs(flux[-1]["ratio"]-1)<2e-5
    assert abs(split[-1]["ratio"]-1)<2e-3
    assert abs(angles[-1]["ratio"]-1)<1e-4
    return {"kind":"floating diagnostics, not proof","flux":flux,
            "scaled_long_scalar_integral":split,"equal_time":angles}


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
