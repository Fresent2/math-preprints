"""Independent rational checks of the empty-word resolvent criterion.

The fast Jacobi matrix is an auxiliary moment model only, not a vertex
algebra. The Gaussian case is the vacuum law of a normalized real linear
Wick smear. The test is necessary in the presence of the full criterion.
"""
from fractions import Fraction as Q
from math import factorial
import sympy as s


def moments(kind,n):
    # Monic basis. Multiplication by x sends p_j to p_(j+1)+a_(j-1)^2 p_(j-1).
    v={0:1}
    out=[1]
    for _ in range(n):
        z={}
        for j,x in v.items():
            z[j+1]=z.get(j+1,0)+x
            if j:
                a2=j if kind=="gaussian" else 4**(j-1)
                z[j-1]=z.get(j-1,0)+a2*x
        v=z
        out.append(z.get(0,0))
    return out


def check(kind,m):
    mu=moments(kind,2*m+2)
    if kind=="gaussian":
        for j in range(m+2):
            assert mu[2*j]==factorial(2*j)//(2**j*factorial(j))
    n=m+1
    gram=s.Matrix(n,n,lambda j,k:mu[j+k+2]+mu[j+k])
    re=s.Matrix([mu[j+1] for j in range(n)])
    im=s.Matrix([mu[j] for j in range(n)])
    inverse=gram.inv()
    err=1-(re.T*inverse*re)[0]-(im.T*inverse*im)[0]
    # Evaluate the orthonormal polynomials at i by a separate recurrence.
    # Ones at j=0,1 are phases removed, with an extra sqrt(j!) for Gaussian.
    c=[Q(1),Q(1)]
    for j in range(1,n):
        val=c[-1]+j*c[-2] if kind=="gaussian" else c[-1]/(2**j)+c[-2]/2
        c.append(val)
    terms=[x*x/(factorial(j) if kind=="gaussian" else 1) for j,x in enumerate(c)]
    ratio=Q(1)/sum(terms)
    assert s.Rational(ratio.numerator,ratio.denominator)==err
    assert 0<ratio<1
    if kind=="fast_jacobi":
        # For j>=2, c_(j+1) <= (3/4) max(c_j,c_(j-1)).
        # Therefore all terms after c_2 occur in successive two-element
        # groups bounded by (3/4)^k. Norm squared <= 3+18/7 = 39/7.
        assert ratio>=Q(7,39)
    return {"polynomial_degree":m,"exact_squared_residual":str(ratio),
            "floor_ppm":int(10**6*ratio)}


def geometric():
    """Quantitative separation for q=4, lambda=3/2, m=2. All bounds rational.

    The weight at k is c*2^(-3k^2). Since 7/8 <= c <= 1, estimates below
    avoid a transcendental normalization. No finite truncation of the law
    is used in the threshold proof.
    """
    # |L_j(-i)| <= C*2^(-j(j+1)) at nodes 1,4,...,4^(n-1).
    # Each of the two reciprocal gap products is at most 3/2 since
    # prod_(k>=1)(1-4^-k) >= 1-sum_(k>=1)4^-k = 2/3.
    # The numerator factors cost <= 2*3/2, including the node 1.
    C=2*Q(3,2)**3
    # The Holder dual sum ignoring c has terms 2^(-(j^2+4j)/3)
    # bounded by 2^-j. Eval norm^4 <= C^4 * 2^3 * (8/7).
    assert C**4*8*Q(8,7) < 12**4
    count=0
    for n in (1,2,4,8,16,32):
        for j in range(n):
            sq=Q(1)
            for k in range(n):
                if k!=j:
                    sq*=Q(1+4**(2*k),(4**k-4**j)**2)
            assert sq<=C*C*Q(1,2**(2*j*(j+1)))
            count+=1
    # At k>=n, |r_n(4^k)| <= 2^(2nk-n(n-1)).
    # For M2 the exponent starts at -n^2+2n, falling at least 1 per step.
    # For M4 complete the square about 4n/3. At most two integers lie
    # at distance in [l,l+1), so sum <= 2 sum_(l>=0) 2^(-3l^2) < 3.
    assert 2*Q(8,7)<3
    exponents=[]
    for n in (16,24,32,48,64):
        e2=-n*n+2*n
        e4=(4*n*n+2)//3+4*n
        for k in range(n,2*n+1):
            for s,e in ((2,e2),(4,e4)):
                actual=-3*k*k+s*(2*n*k-n*(n-1))
                if s==2:
                    assert actual==e-(2*n+3*(k-n))*(k-n)
                else:
                    assert 3*actual==4*n*n+12*n-(3*k-4*n)**2 and actual<=e
        # M2^2*M4 <= 12 * 2^(2e2+e4) < 2^(4+2e2+e4).
        e=4+2*e2+e4
        assert e<0
        exponents.append([n,e])
    return {"q":4,"lambda":"3/2","m":2,
            "finite_lagrange_checks":count,
            "all_polynomial_errors_M4_lower_bound":"1/20736",
            "degree_and_log2_upper_bound_on_M2_squared_times_M4":exponents}


def logarithmic_separation():
    """Exact exponents for section 6.4. The node masses are proportional
    to q^(-j^2-2j). All computations are symbolic."""
    n,l,j=s.symbols("n l j",integer=True,nonnegative=True)
    k=n+l
    a=-k*k-2*k
    b=n*k-n*(n-1)/2
    assert s.expand(a+2*b+n+2*l+l*l)==0
    assert s.expand(a+4*b+(k-2*n+1)**2-2*n*n+2*n-1)==0
    lam=-j*(j+1)/2
    assert s.expand(2*lam+j*j+2*j-j)==0
    assert s.expand(4*lam+j*j+2*j+j*j)==0
    return {"M2_exponent":"-n-2*l-l^2","M4_exponent":"2*n^2-2*n+1-(k-2*n+1)^2",
            "low_dual_exponent":"j","high_dual_exponent":"-j^2/3"}


def run():
    out={}
    for kind in ("gaussian","fast_jacobi"):
        seq=[check(kind,m) for m in (0,1,2,3,5,8,12,16)]
        assert all(Q(v["exact_squared_residual"])<Q(u["exact_squared_residual"])
                   for u,v in zip(seq,seq[1:]))
        out[kind]=seq
    out["geometric_separation"]=geometric()
    out["logarithmic_separation"]=logarithmic_separation()
    return out


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
