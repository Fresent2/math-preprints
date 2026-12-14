"""Exact rational Taylor and extrapolation tests for the one-sided theorem.

No quadrature, domain inference from finite matrices, or floating tolerance.
The polynomial recursion takes place after dividing by the nonzero part of
the flat bump. Terms are compared by rational-function equality.
"""
from math import comb, factorial
import sympy as S

t, k, e = S.symbols("t k e", real=True)
logder = -2*t/(1-t*t)**2

def derivative(R):
    return S.cancel(S.diff(R,t) + logder*R)

def check(J, P, root=None):
    """P is a real polynomial with at most one simple interior root."""
    assert J>0 and J%2==1
    Q = S.cancel(P/(t-root)) if root is not None else S.Integer(0)
    # Derive both coefficients directly from the exponentials; k -> i*d/dt.
    left=(S.exp(-e*k/2)-S.exp(e*k/2))/S.I
    right=(S.exp(-e*k/2)+S.exp(e*k/2))/2
    signs=[]
    for j in range(J+1):
        pair=[]
        for op in (left,right):
            factor=S.diff(op,e,j).subs({e:0,k:S.I})/factorial(j)
            pair.append(S.cancel(factor))
        assert pair[0]==(-2*(-1)**((j-1)//2)*S.Rational(1,2**j*factorial(j)) if j%2 else 0)
        assert pair[1]==(0 if j%2 else (-1)**(j//2)*S.Rational(1,2**j*factorial(j)))
        signs.append(pair)
    # dG[j][a] = (d/dt)^a (alpha*g_j) / alpha.
    dP=[P]
    for j in range(J):
        dP.append(derivative(dP[-1]))
    dG={}
    constants=[]
    pole_orders=[]
    for l in range(1,J+1,2):
        rhs=sum(signs[l-j][1]*dG[j][l-j] for j in dG)
        R=S.cancel(signs[l][0]*dP[l]-rhs)
        c=S.cancel(R.subs(t,root)/Q.subs(t,root)) if root is not None else S.Integer(0)
        g=S.cancel(R-c*Q)
        psi=S.cancel(g/P)
        top,bot=psi.as_numer_denom()
        assert S.degree(top,t)<=S.degree(bot,t)
        poles=S.roots(bot,t)
        assert sum(poles.values())==S.degree(bot,t)
        assert all(b.is_real and abs(b)>=1 for b in poles)
        pole_orders.append(max(poles.values(),default=0))
        constants.append(str(c))
        dG[l]=[S.cancel(P*psi)]
        for j in range(J-l):
            dG[l].append(derivative(dG[l][-1]))
        # Insert every arithmetic-mean coefficient back into the original kernel.
        recon=c*Q+sum(signs[l-j][1]*dG[j][l-j] for j in dG)
        assert S.cancel(recon-signs[l][0]*dP[l])==0
    if root is not None:
        assert constants[0]=="-1"
    else:
        assert set(constants)=={"0"}
    return {"polynomial":str(P),"root":str(root),"J":J,
            "odd_coefficients":constants,"max_pole_orders":pole_orders,
            "reinserted_through_J":True}

def run():
    ntests=0
    for M in range(1,49):
        weights=[(-1)**(j+1)*comb(M,j) for j in range(1,M+1)]
        for a in range(M):
            assert sum(c*j**a for j,c in enumerate(weights,1)) == int(a==0)
            ntests+=1
    return {"extrapolation_moments":ntests, "heat_kernel":[
        check(11,t,S.Integer(0)), check(7,(t-S.Rational(1,3))*(t+2),S.Rational(1,3)),
        check(7,t+2),check(7,S.Integer(1))]}

if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
