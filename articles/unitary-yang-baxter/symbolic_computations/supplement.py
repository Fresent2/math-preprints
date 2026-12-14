"""Additional exact checks for cyclic coefficients, low layers, charges and traces."""
from __future__ import annotations
from collections import Counter
from functools import lru_cache
from itertools import product, permutations
from math import comb, gcd
import sympy as s
from . import yb as y
from .database import ROOT, save

OUT=ROOT/'exact_certificates'


@lru_cache(None)
def roots(order):
    """Return integer coordinates of powers of exp(2*pi*i/order)."""
    x=s.Symbol('x')
    f=s.Poly(s.cyclotomic_poly(order,x),x,domain=s.ZZ)
    k=f.degree()
    out=[]
    v=s.Poly(1,x,domain=s.ZZ)
    for _ in range(order):
        out.append(tuple(int(v.nth(i))for i in range(k)))
        v=(v*s.Poly(x,x,domain=s.ZZ)).rem(f)
    assert v==s.Poly(1,x,domain=s.ZZ)
    return tuple(out)


def coefficient_test(n,b,order):
    """b are exponents for normalized full-support coefficients, nu=1."""
    assert len(b)==n and order%n==0
    unit=roots(order)
    q=order//n
    def equal(left,right=()):
        h=Counter(x%order for x in left)
        h.subtract(x%order for x in right)
        return all(sum(m*unit[k][i] for k,m in h.items())==0 for i in range(len(unit[0])))
    def c(x):
        return b[x%n]
    for t in range(1,n):
        if not equal(c(x+t)-c(x) for x in range(n)):return False,False
    for a,t in product(range(n),repeat=2):
        lhs=(c(t)+c(a-j)+c(j)-q*j*t for j in range(n))
        rhs=(c(a)+c(j)+c(t-j)-q*a*j for j in range(n))
        if not equal(lhs,rhs):return True,False
    return True,True


def cyclic():
    out={}
    for n in (2,3,5,7,8,11,13,15,17,19):
        valid=[]
        for h in range(n):
            b=[(h*x*(x-(n%2)))%(2*n) for x in range(n)]
            a,d=coefficient_test(n,b,2*n)
            assert a==(gcd(h,n)==1)
            assert (a and d)==((h*h-1)%n==0)
            if a and d:
                for l in {1,n-1}:
                    assert coefficient_test(n,[(z+2*l*x)%(2*n) for x,z in enumerate(b)],2*n)==(True,True)
                valid.append(h)
        out[str(n)]=valid
    # Additional nonquadratic order-eight case, type II_{1,i}(1) from GR.
    b=(0,0,2,4,0,4,2,0)
    assert coefficient_test(8,b,8)==(True,True)
    first=[(b[(i+1)%8]-b[i])%8 for i in range(8)]
    assert len({(first[(i+1)%8]-first[i])%8 for i in range(8)})>1
    return dict(accepted_exponents=out,formula='zeta_(2n)^(h*x*(x-(n mod 2)))',
                extra_linear_shifts=[1,-1],GR_type_II_1_i_at_1=b)


def modular_image_rank(n):
    """Rank of the algebra of the real qutrit example reduced over F_17.

    Words span by multiplication on the left. Sparse modular elimination
    gives a lower bound in characteristic zero; the block decomposition
    in the manuscript supplies the upper bound.
    """
    p=17
    d=3**n
    R=y.example(real=True)
    # On nonzero entries sqrt(2) maps to 6, so its inverse maps to 3.
    def coeff(x):
        v=s.expand(x).subs(s.sqrt(2),6)
        return (int(s.numer(v))*pow(int(s.denom(v)),-1,p))%p
    C=[[ (i,coeff(R[i,j])) for i in range(9) if R[i,j]!=0]for j in range(9)]
    G=[]
    for pos in range(1,n):
        m=3**(n-pos-1)
        G.append([[ (j+(v-(j//m)%9)*m,k) for v,k in C[(j//m)%9]]for j in range(d)])
    def act(A,M):
        B={}
        for key,value in M.items():
            i,j=divmod(key,d)
            for a,u in A[i]:
                h=a*d+j
                B[h]=(B.get(h,0)+u*value)%p
                if not B[h]:del B[h]
        return B
    def reduce(v):
        while v:
            i=min(v)
            if i not in basis:
                u=pow(v[i],-1,p)
                v={j:u*w%p for j,w in v.items()}
                basis[i]=v
                queue.append(v)
                return
            u=v[i]
            for j,w in basis[i].items():
                v[j]=(v.get(j,0)-u*w)%p
                if not v[j]:del v[j]
    basis,queue={},[]
    reduce({j*(d+1):1 for j in range(d)})
    for v in queue:
        for A in G:
            reduce(act(A,v))
    return len(basis)


def layers():
    answer={}
    # The two-strand labels P+ and P- correspond to the two Bell roots,
    # L to the pure line, X+ and X- to the two mixed roots.
    dims={'1':1}
    for n in range(2,10):
        if n==2:
            pred={x:['1']for x in ('L','X+','X-','P+','P-')}
        elif n==3:
            pred={'0':['L'],'1':['L','X+','X-'],'2+':['P+','X+','X-'],
                  '2-':['P-','X+','X-'],'3':['P+','P-']}
        else:
            pred={}
            for k in range(n+1):
                for sign in ['+','-'] if k>0 and k%2==0 else ['']:
                    key=str(k)+sign
                    pred[key]=([key] if key in dims else [])+[
                        name for name in dims if name.rstrip('+-')==str(k-1)]
        dims={j:sum(dims[x]for x in v)for j,v in pred.items()}
        rank=sum(k*k for k in dims.values())
        formula=(5 if n==2 else sum(comb(n,k)**2*2**max(0,k-1)for k in range(n+1)))
        assert rank==formula
        if n>=3:
            for j,v in dims.items():
                k=int(j.rstrip('+-'))
                assert v==comb(n,k)*2**max((k-1)//2,0)
        low=modular_image_rank(n) if n<=4 else None
        if low is not None:assert low==rank
        answer[n]=dict(predecessors=pred,dimensions=dims,algebra_dimension=rank,F17_span=low)
    return answer


def test_localization():
    R=y.glue(s.eye(4),s.eye(1))
    h=s.diag(s.Rational(1,4),s.Rational(1,4),s.Rational(1,2))
    assert y.verify(R) and y.enhancement_check(R,h,1,s.Rational(1,2))
    assert y.exact_zero(y.ptr(R)*h-s.eye(3)/2)
    Pc=[(s.eye(9)+i*R)/2 for i in (1,-1)]
    Ea=[s.diag(1,1,0),s.diag(0,0,1)]
    A=[]
    moments=[]
    for P in Pc:
        m=[[s.trace(y.tensor(e,f)*P)for f in Ea]for e in Ea]
        assert all((2*x).is_Integer for row in m for x in row)
        A.append([x/2-z for x,z in zip(*m)])
        v=s.trace(y.tensor(h,h)*P)
        w=s.trace(y.tensor(h,h,h)*y.local(P,3,1)*y.local(P,3,2))
        assert v**2==w
        moments.append([str(v),str(w)])
    assert s.Matrix(A).rank()==1
    a=s.Matrix(A+[[2,1]]).solve_least_squares(s.Matrix([0,0,1]))
    assert a==s.Matrix([s.Rational(1,4),s.Rational(1,2)])
    for word in ([],[1],[1,2],[1,-2,1],[1,1,2,2,1],[2,-1,2,1]):
        lhs=s.trace(y.braid(R,3,word)*y.tensor(h,h,h))
        rhs=s.trace(y.braid(y.flip(2),3,word))/8
        assert lhs==rhs
    return dict(matrix_mean=str(s.trace(R)/9),weighted_mean=str(s.trace(y.tensor(h,h)*R)),
                moments=moments,difference_rows=[[str(x)for x in row]for row in A],
                normalized_weights=[str(x)for x in a])


def resonance(c=s.Rational(3,5),z=s.Rational(4,5)):
    """The 4-state rotation example. Basis pairs (0,3) and (1,2) are mixed."""
    p=s.diag(1,1,0,0)
    q=s.eye(4)-p
    F=y.flip(4)
    A=s.Matrix(y.tensor(p,q))
    A[3,3]=A[6,6]=c
    A[3,6],A[6,3]=-z,z
    return y.tensor(p,p)+y.tensor(q,q)+F*A+A.T*F


def check_resonance():
    R=resonance()
    H=s.diag(0,1,2,3)
    h=s.diag(1,2,1,2)/3
    assert y.verify(R) and R**2==s.eye(16)
    assert y.exact_zero(y.comm(R,y.tensor(H,s.eye(4))+y.tensor(s.eye(4),H)))
    assert y.ptr(R)==2*s.eye(4)
    assert y.enhancement_check(R,h) and y.enhancement_check(R,s.eye(4)/2)
    assert R[9,3]==s.Rational(4,5)
    for w,c in [([],3),([1],2),([1,2],1),([1,1],3),([1,2,1],2)]:
        assert y.invariant(R,3,w,h)==2**c
    c,z,x,t=s.symbols('c s x y',real=True)
    M=s.Matrix([[1,c*t-z*x],[z*t+c*x,x*t]])
    v=M.det()-z*(c*x*x+2*z*x*t-c*t*t)
    assert s.simplify(v-(1-z*z-c*c)*x*t)==0
    return dict(c='3/5',s='4/5',rank=y.realign(R).rank(),lie_dimension=len(y.infinitesimal(R)),
        flip_pairing=str(s.trace(y.flip(4)*R)),matrix=[[str(x) for x in a]for a in R.tolist()])


def main():
    OUT.mkdir(exist_ok=True)
    vals=dict(cyclic=cyclic(),qutrit=layers(),product_trace=test_localization(),
              mixed_charge=check_resonance())
    save(OUT/'supplement.json',vals)
    print('Supplement verified, layers',[(n,a['algebra_dimension'])for n,a in vals['qutrit'].items()])


if __name__=='__main__':
    main()

