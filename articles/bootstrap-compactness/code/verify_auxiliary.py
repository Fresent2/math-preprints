"""Exact arithmetic checks attached to the analytic estimates.
These are logical and normalization checks, not substitutes for the proofs.
"""
from fractions import Fraction as Q
from math import factorial,comb
from verify_bernstein import check
import json

def exp_up(q):
    check(q>0,"expected positive input")
    k=q.numerator.bit_length()-q.denominator.bit_length()
    return k if q<=Q(2)**k else k+1

def filtered_bound():
    # Example of the implication in Proposition 4. No high-order solver.
    d,q=4,3
    M0=4; z=Q(3,4);r=2*z-1;smaller=Q(1,4)
    N=524289; T=16384; K=T//128
    n=T//3
    if n%2==0:n-=1
    check(N-1>=32*d/(1-z) and T<=(1-z)*(N-1)/8 and K<n<=N and T>q+n-1,"filter hypotheses")
    bn=comb(q+n-1,n)
    odd=((1-r)**(-q)-(1+r)**(-q))/2
    D=2*M0*(1+r)**q/(1-z)*((1-r)**(-q)+4*odd)
    t=smaller/r
    hi=t**(K+1)*((K+2)-(K+1)*t)/(1-t)**2
    part1=Q(2*(K+1)*(T+q+K)**K*factorial(n)*bn*M0,factorial(K)*(T-q-n+1)**n)
    part2=2*D*(1-r)**(-q)*hi
    check(part1+part2< Q(1,2**95),"cutoff bound")
    return {"N":N,"d":d,"external":"3/2","M_bound":M0,"T":T,"K":K,"n":n,
            "zeta":str(z),"smaller_radius":str(smaller),"D_zeta":str(D),
            "upper_log2":[exp_up(x) for x in (part1,part2,part1+part2)]}

def inequalities():
    # sqrt(2) > 7/5, all roots and denominators have fixed signs.
    check(Q(7,5)**2<2,"root bound")
    check(Q(11,10)/(Q(7,5)*Q(6,5)-Q(11,10))<2,"sigma mass")
    check(550+171*2*Q(16,5)**2<4053,"epsilon mass")
    check(Q(11,10)<Q(3,2) and 2**3<3**2,"crossed factor")
    check(2*4053<(276//3-1)**2,"mixed mass")
    b=Q(7,45)*Q(6,25)**2/(8*Q(66,5)*276)
    check(b>Q(1,4000000),"free boundary")
    # Representative values for the projection at a resonant half-integer.
    samples=0
    for j in (2,4,8,18):
        for t in (Q(1,4),Q(1,2),Q(1),Q(5,2),Q(9,4)):
            for r in range(13):
                h=j+2*r+t
                d=Q(1)
                for i in range(1,r+1):
                    prev=d
                    d*=Q(2*i-1,2*i)*(h-i)/(h-i-Q(1,2))
                    check(0<d<prev,"projection monotonicity")
                    samples+=1
    return {"lower_a_minus_half":str(b),"contour_ratios_checked":samples}

def exponential_cost():
    """Test the change of basis in Proposition 18 in two independent ways.

    The exact recurrence for normalized k gives the forward triangular matrix.
    The inverse matrix is the residue formula with the (1-r^2) Jacobian.
    Their product must be the identity through the indicated degree.
    """
    from verify_bernstein import S,R
    check(R*S(Q(17),Q(12))==S(Q(1)),"Blaschke radius")
    e_upper=sum(Q(1,factorial(k)) for k in range(7))+Q(8,7*factorial(7))
    check(e_upper<Q(11,4) and e_upper**2/16<Q(1,2),"tail base")
    D=64
    C=[comb(2*m,m) for m in range(D+1)]
    prod=0
    for i in range(1,D+1):
        coeff=[Q(0)]*(D+1)
        for h in range(i,D+1,2):
            m=h-1
            def term(j):
                return Q(C[j]*C[m-j],C[m]) if 0<=j<=m else Q(0)
            d=(h-i)//2
            # Weight of k_{2h} times 4^h, so the leading radial term is r^h.
            w=term(d)-term(d-1)
            for j in range((D-h)//2+1):
                coeff[h+2*j]+=w
                w*=Q((2*j+1)*(h+j),(j+1)*(2*h+2*j+1))
        for j in range(1,D+1):
            check(coeff[j]==int(i==j),"inverse radial matrix")
            prod+=1
    # Exact univariate center interpolation at p=17-12 sqrt(2).
    # ((p+X)/(1+pX))^k * ((1+pX)/(p+X))^k = 1 mod X^(N+1).
    inv=S(Q(17),Q(12))
    def series(k,u):
        powers=[S(Q(1))]
        for i in range(1,D+k+1):powers.append(powers[-1]*u)
        return [sum((powers[k-j]*comb(k,j)*powers[n-j]*
                     ((-1)**(n-j)*comb(k+n-j-1,n-j)) for j in range(min(k,n)+1)),S(Q(0)))
                for n in range(D+1)]
    for k in (1,2,3,5):
        u=series(k,R);v=series(k,inv)
        for i in range(D+1):
            check(sum((u[j]*v[i-j] for j in range(i+1)),S(Q(0)))==S(Q(int(i==0))),"interpolation")
    return {"cutoff":D,"radial_inverse_entries":prod,"interpolation_indices":[1,2,3,5],
            "exp_one_upper":str(e_upper),"cost_base_lower_power_8":2,
            "cost_base_upper_rational_sqrt2":[17,12]}

def wick_modes():
    # (annihilation)^2 norm on |3>, commutator and Gram coefficient.
    for n in range(16):
        check((n+1)-n==1 and n*(n-1)+n==n*n,"oscillator")
    for xi in (Q(-1),Q(-1,2),Q(0),Q(1,3),Q(1)):
        det=3+6*xi**2-9
        check(det==-6*(1-xi**2) and (det<0)==(abs(xi)<1),"Gram determinant")
    return {"determinant_polynomial_in_xi":[-6,0,6],"example_at_one_third":"-16/3"}

def edge_bounds():
    """Exact constants and independent finite checks of the moment signs."""
    check(Q(3,4)**5>Q(1,5) and Q(3,4)**2>Q(1,2),"window radius")
    check(16*Q(1,5)*4**2*Q(35,27)**2<100,"crossing prefactor")
    check(100**11<13**20 and 5**11<3**20,"large-spin constants")
    top=32*40*3*13*3
    check(top<2**18,"band estimate")
    check(Q(1,9)*Q(9,16)*Q(1,4)==Q(1,64),"window lower bound")
    # beta integral: (1-y)^t >= (15/16)^(5/2), y<=1/16
    check(Q(15,16)**5>Q(3,4)**2,"Euler prefactor")
    check(min(Q(3,4)*Q(1,16)*Q(1,2),Q(3,4)*Q(1,4)*Q(1,2)*Q(1,2))>=Q(1,64),"logarithm")
    stress=Q(8,4000000**2*90)*Q(3,8)*Q(1,3*64**2)
    eps=Q(2,100)*Q(7,45)*Q(1,9*64**2)
    check(stress>Q(1,2**63) and eps>Q(1,2**24),"crossed lower constants")
    check(stress/(4*top)>Q(1,2**83) and eps/(4*top)>Q(1,2**44),"explicit deficit")
    count=0
    for J in (2,4,8,20):
        for t in (Q(1,2),Q(7,10),Q(1),Q(5,2),Q(8)):
            for length in (1,2,8,26):
                h=t+J+2*length
                u=[Q(1)];d=[Q(1)];last=Q(0)
                for i in range(1,length+1):
                    d.append(d[-1]*Q(2*i-1,2*i)*(h-i)/(h-i-Q(1,2)))
                    check(d[-2]-d[-1]>=Q(1,5*i**3),"coefficient decay")
                    u.append(u[-1]*Q(2*i-1,2*i)*(t+i-1)/(t+i-Q(1,2))/64**2)
                    v=sum(d[k]*u[i-1-k] for k in range(i))-sum(d[k]*u[i-k] for k in range(i+1))
                    check(v>=u[i] and (Q(1,3)<=v<=1 if i==1 else v<=3*last),"adjacent moment comparison")
                    last=v
                    count+=1
    return {"stress_factor":str(stress),"epsilon_factor":str(eps),"band_upper":top,
            "projection_comparisons":count,"deficit_exponents":[-83,-44]}

def verify(verbose=True):
    result={"conditional_filter":filtered_bound(),"constants":inequalities(),"exponential_cost":exponential_cost(),"six_point":wick_modes(),
            "twist_edges":edge_bounds()}
    if verbose:print(json.dumps(result,sort_keys=True))
    return result
if __name__=="__main__":verify()

