"""Independent arithmetic tests of the two-cone compatibility calculation."""
from fractions import Fraction as Q
from math import comb, factorial
from itertools import product
import sympy as S


def cone_rank(delta,h,l,j):
    # Joint traceless irrep of shape (h-2l-j,j) is an sl2-string.
    # Use the monomial basis A^(m-i) B^i times the determinant^j.
    # Coefficients from the cone equation, recomputed before cancellation.
    m=h-2*l-2*j
    low=l+j
    pol=[]
    for b in range(h+2):
        row=[0]*(m+1)
        i=b-low
        if 0<=i<=m:
            # e(k^l T) reduced on both cones, with Delta_v contribution.
            row[i]+=2*(b-1)*i-2*l*i+2*delta*i
        if 0<=i-1<=m:
            row[i-1]+=2*(b-1)*(h-b+1)-2*delta*(b-1)
        if any(row):pol.extend([row,row[::-1]])
    # Symmetric exchange of the neighbour points multiplies the determinant by -1.
    for i in range(m+1):
        row=[0]*(m+1)
        row[i]=1
        row[m-i]-=(-1)**j
        if any(row):pol.append(row)
    M=S.Matrix(pol) if pol else S.zeros(0,m+1)
    null=M.nullspace()
    # h=2δ, j>1 violates the independent first lowering bound.
    expected=int((l==delta and j==0 and m%2==0) or (h==2*delta and m==0 and j%2==0))
    assert len(null)==expected,(delta,h,l,j,m,null)
    if expected:
        assert list(null[0])==[(-1)**i*comb(m,i) for i in range(m+1)]
    return len(null)


def symbolic():
    delta,h,b,l=S.symbols("delta h b l")
    R,T,U=S.symbols("R T U")
    # R=H_{b-1}, T=E(H_b), U=k times coefficient of the normal lift.
    actual=2*(b-1)*((h-b+1)*R+T+2*U) -2*l*T-4*(delta+b-1)*U-2*delta*((b-1)*R-T-2*U)
    required=2*((b-1)*(h-b+1-delta)*R+(delta+b-l-1)*T)
    assert S.expand(actual-required)==0
    # Direct calculation of common Laplacian in the distance variables:
    # dS/du+dS/dv=0 and the mixed derivative coefficient is 8k.
    d,z,t,k,a,c=S.symbols("d z t k a c")
    m=z**(a-delta)*t**c
    op=4*z*S.diff(m,z,2)+4*t*S.diff(m,t,2)+8*k*S.diff(m,z,t)+2*d*(S.diff(m,z)+S.diff(m,t))
    assert S.simplify(S.diff(op,k)*z*t/m-8*c*(a-delta))==0
    # Check the nontrivial commutator comparison against the allowed solution.
    j,n=S.symbols("j n",integer=True, nonnegative=True)
    eq=(2*delta-l)*(h-1-l)-delta*(h-delta-1)
    assert S.expand(eq.subs({h:n+2*delta,l:delta-j})-j*(n+2*delta-1+j))==0
    return {"cone_normal_cancelled":True,"mixed_coefficient":"8 (a-delta) c k",
            "remaining_factor":"j*(n+2*delta-1+j)"}


def odd():
    data=[]
    z=S.Symbol("z")
    for d in range(3,20,2):
        r=(d-1)//2
        residue=S.residue((1-z**2)**(-r),z,-1)
        assert residue==S.Rational(comb(2*r-2,r-1),2**(2*r-1))
        # epsilon winds once, 1+c winds twice.
        data.append(dict(d=d,residue=str(residue),log_coefficient=str(2*residue)))
    # Recurrence for differentiation of the Green pairing between regular
    # waves; nonzero constant in units of the area of the sphere.
    x,t=S.symbols("x t",positive=True)
    for d in range(3,15):
        p=d-2
        for k in range(10):
            ans=S.rf(p,2*k)
            assert S.simplify(S.diff((x-t)**(-p),t,2*k)*(x-t)**(p+2*k)-ans)==0
        assert S.simplify(-t**(d-1)*S.diff(t**(-p),t)-p)==0
    return data


def run(max_h=15):
    ncase=0
    results=[]
    for delta in range(1,6):
        successes=[]
        removed=[]
        for h in range(1,max_h+1):
            for l in range(h//2+1):
                for j in range((h-2*l)//2+1):
                    if cone_rank(delta,h,l,j):
                        (removed if j>1 and h==2*delta else successes).append([h,l,j])
                    ncase+=1
        assert successes==[[h,delta,0] for h in range(2*delta,max_h+1,2)]
        results.append(dict(d=2+2*delta,allowed=successes,excluded_by_unitarity=removed))
    return dict(symbolic=symbolic(),finite_cases=ncase,tests=results,odd=odd())


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

