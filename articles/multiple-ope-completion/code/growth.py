"""Exact Taylor Gram calculations, a sparse-density failure, and high-energy growth."""
from functools import lru_cache
from math import comb, factorial, prod
from fractions import Fraction as F
from decimal import Decimal, localcontext
import sympy as sp


@lru_cache(None)
def indices(k,d):
    if d==1:
        return ((k,),)
    return tuple((i,)+tail for i in range(k+1) for tail in indices(k-i,d-1))


def mf(a):
    return prod(factorial(t) for t in a)


@lru_cache(None)
def kernel(k,d,h):
    """[x^alpha y^beta] of (1-2xy+x^2 y^2)^(-h) at degree k on each side."""
    basis=indices(k,d)
    pos={u:i for i,u in enumerate(basis)}
    g=sp.zeros(len(basis))
    for r in range(k//2+1):
        s=k-2*r
        fac=(-1)**r*2**s*sp.rf(h,k-r)/(factorial(r)*factorial(s))
        for gamma in indices(s,d):
            base=fac*factorial(s)/mf(gamma)
            for a in indices(r,d):
                i=pos[tuple(t+2*u for t,u in zip(gamma,a))]
                for b in indices(r,d):
                    j=pos[tuple(t+2*u for t,u in zip(gamma,b))]
                    g[i,j]+=base*factorial(r)**2/(mf(a)*mf(b))
    assert g==g.T and g[0,0]==sp.rf(2*h,k)/factorial(k)
    return g


@lru_cache(None)
def inverse_kernel(k,d,h):
    return kernel(k,d,h).inv(method="DM")


def double_trace_weight(n,d,h):
    # The dual polynomial evaluates Delta_p^n f(p,-p) at zero.
    # It annihilates total translations. It is symmetric, so its squared
    # norm is computed in the unsymmetrized tensor product. The external
    # two-particle ket is sqrt(2) Sym(exp(P.x) tensor 1).
    norm=sp.S.Zero
    for k in range(2*n+1):
        s=2*n-k
        a,b=indices(k,d),indices(s,d)
        w=sp.zeros(len(a),len(b))
        for i,alpha in enumerate(a):
            for j,beta in enumerate(b):
                twice=tuple(x+y for x,y in zip(alpha,beta))
                if any(t%2 for t in twice): continue
                lam=tuple(t//2 for t in twice)
                w[i,j]=(-1)**s*(factorial(n)//mf(lam))*prod(comb(t,x) for t,x in zip(twice,alpha))
        if k==2*n:
            assert w[0,0]==1
        norm+=(w.T*inverse_kernel(k,d,h)*w*inverse_kernel(s,d,h)).trace()
    assert norm>0
    return sp.factor(2/norm)


def double_trace_check(n,d,h):
    # Karateev, Kravchuk and Simmons-Duffin, arXiv:1809.05111 (3.119),
    # J=0 and equal external dimensions, with two identical-scalar contractions.
    nu=sp.Rational(d,2)
    return sp.factor(2*(sp.rf(h,n)*sp.rf(h-nu+1,n))**2/
             (factorial(n)*sp.rf(nu,n)*sp.rf(2*h+n-d+1,n)*sp.rf(2*h+n-nu,n)))


def dirichlet_coefficients(j):
    """Integer expansion in exp[-lambda*(t-1)] for the paper's p_j, R'_j=j."""
    if j==0:
        return {F(0):1}
    n=3**j
    m=n*j
    return {F(m+l,j):(-1)**l*comb(m+l-1,l)*comb(2*m,m-l) for l in range(m+1)}


def evaluate_block_form(values):
    # c_j=2^(j+1), the omitted next p is zero.
    assert values
    return sum(2**(j+1)*(x-y)**2 for j,(x,y) in enumerate(zip(values,values[1:]+[0])))-values[0]**2


def kernel_obstruction():
    rows=[]
    for j in range(6):
        coeff=dirichlet_coefficients(j)
        assert sum(coeff.values())==1
        if j:
            assert min(coeff)==3**j and max(coeff)==2*3**j
        x=[1]*(j+1)
        y=x+[1]
        a=evaluate_block_form(x)
        b=evaluate_block_form(y)
        xy=[u+v for u,v in zip(x+[0],y)]
        off=F(evaluate_block_form(xy)-a-b,2)
        assert a==2**(j+1)-1 and off==-1
        # Compress the exact coefficient matrix to block coordinates.
        # The pullback of this form gives the original finite sections.
        tri=sp.zeros(j+1)
        for k in range(j+1):
            tri[k,k]=2**(k+1)+(2**k if k else -1)
            if k:
                tri[k-1,k]=tri[k,k-1]=-2**k
        assert all(tri[:k,:k].det()>0 for k in range(1,j+2))
        assert sum(tri)==a
        rows.append(dict(block=j,frequencies=len(coeff),left=str(min(coeff)),right=str(max(coeff)),
                         l1_digits=len(str(sum(map(abs,coeff.values())))),integer_sum=1,
                         square=a,staggered=int(off),compressed_det=str(tri.det())))
    return rows


def toy():
    out=[]
    with localcontext() as ctx:
        ctx.prec=60
        for s,t in ((1,1),(2,3)):
            acc=Decimal(0)
            for e in range(1,65):
                acc+=Decimal(e*e-(2+s+t)*e).exp()
                if e in (2,4,8,16,32,64):
                    out.append(dict(s=s,t=t,E=e,log10_sum=str(+acc.log10())))
    return out


def run(max_n=3):
    out={"AB_model":toy(),"dirichlet":kernel_obstruction()}
    rows=[]
    for d in (3,4):
        h=d
        for n in range(max_n+1):
            e=2*h+2*n
            w=double_trace_weight(n,d,h)
            assert w==double_trace_check(n,d,h)
            # t=log 2 on both sides. The n-th changed primary alone
            # bounds the entire positive square-cutoff sum from below.
            b=sp.Integer(2)**(e*e)/w
            bound=b*w*sp.Integer(2)**(-2*e)
            assert bound==2**(e*e-2*e)
            rows.append(dict(d=d,h=h,n=n,energy=e,c_squared=str(w),added_coupling=str(b),
                             cutoff_lower_bound=str(bound),log2_lower_bound=e*e-2*e))
    out["scalar_double_traces"]=rows
    return out


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))


