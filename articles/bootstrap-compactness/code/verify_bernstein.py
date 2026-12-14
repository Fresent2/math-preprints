"""Independent Python-standard-library verifier. No polynomial package or input evaluation.

For each piece, verify equality to the state expression on a unisolvent rational
grid. Degrees are derived independently from the formulas. Grid points are used
only for exact polynomial identities. Positivity is proved from ALL coefficients.
"""
from fractions import Fraction as Q
from math import comb
from itertools import product
from pathlib import Path
import json
from dataclasses import dataclass
FILE=Path(__file__).resolve().parents[1]/"certificates"/"bernstein_3d.json"

def check(condition, message):
    if not condition: raise ArithmeticError(message)

@dataclass(frozen=True)
class S:
    a:Q
    b:Q=Q(0)
    def __add__(x,y):
        if not isinstance(y,S): y=S(y)
        return S(x.a+y.a,x.b+y.b)
    __radd__=__add__
    def __neg__(x): return S(-x.a,-x.b)
    def __sub__(x,y): return x+(-y)
    def __rsub__(x,y): return y+(-x)
    def __mul__(x,y):
        if not isinstance(y,S): y=S(y)
        return S(x.a*y.a+2*x.b*y.b,x.a*y.b+y.a*x.b)
    __rmul__=__mul__
    def sign(x):
        a,b=x.a,x.b
        if a==b==0:return 0
        if a>=0 and b>=0:return 1
        if a<=0 and b<=0:return -1
        return 1 if (a*a>2*b*b)==(a>0) else -1
rt=S(Q(0),Q(1))
R=S(Q(17),Q(-12))

def state(E,j,q):
    # Equivalent polynomial after collecting terms in A=sqrt(2)*E-q.
    A=rt*E-q
    return 4*A*A*A + Q(7,2)*A*(q-A) - Q(23,4)*A + q*Q(1,4) - 5*(A-1)*j*(j+1) - Q(1,5)

def expected(name,x,j,q,lo,hi):
    if name=="j0_remainder":return state(x+Q(9,2),0,q)
    if name=="j2":return state(x+3,2,q)
    if name=="spin_tail":return state(Q(9,2)+x+j,4+j,q)
    X=lo+x*(1 if hi is None else hi-lo)
    D=X+Q(1,2)
    return (6*X*(D+1)*state(D,0,q) +
            R*D*((D+1)*state(D+2,0,q)+8*X*state(D+2,2,q)))

def basis(n,u,bern):
    if not bern: return [u**i for i in range(n+1)]
    return [comb(n,i)*u**i*(1-u)**(n-i) for i in range(n+1)]

def verify(file=FILE, verbose=True):
    cert=json.loads(Path(file).read_text(encoding="utf8"))
    check(cert["L"]==[-4,4,-5] and cert["margin"]=="1/5" and
          cert["q"]=="1+t/3, 0<=t<=1" and cert["field"]=="a+b*sqrt(2)" and
          cert["order"]=="x,j,t (t fastest)","metadata")
    edge=[Q(0),Q(1,16),Q(1,8),Q(1,4),Q(1,2),Q(1),None]
    specs=[("j0_remainder",None,None,[3,0,3]),("j2",None,None,[3,0,3]),
           ("spin_tail",None,None,[3,3,3])]
    specs += [("scalar_pair",a,b,[5,0,3]) for a,b in zip(edge,edge[1:])]
    check(len(cert["pieces"])==len(specs),"incomplete coverage")
    total=zeros=0
    for obj,(name,lo,hi,degs) in zip(cert["pieces"],specs):
        check(obj["piece"]==name and obj["degree"]==degs and
              obj["shift"]==(None if lo is None else str(lo)) and
              obj["end"]==(None if hi is None else str(hi)),name+" domain")
        I,J,K=degs
        cs=[S(Q(a),Q(b)) for a,b in obj["coeff"]]
        check(len(cs)==(I+1)*(J+1)*(K+1),name+" coefficient count")
        check(all(c.sign()>=0 for c in cs),name+" sign")
        check(cs[0].sign()==1,name+" constant")
        for ix,ij,it in product(range(I+1),range(J+1),range(K+1)):
            x,j,t=Q(ix,I),Q(ij,max(J,1)),Q(it,K)
            terms=product(basis(I,x,hi is not None),basis(J,j,False),basis(K,t,True))
            val=sum((c*(u*v*w) for c,(u,v,w) in zip(cs,terms)),S(Q(0)))
            check(val==expected(name,x,j,1+t/3,lo,hi),f"{name} identity at {ix},{ij},{it}")
        nz=sum(c.sign()==0 for c in cs)
        if verbose: print(name,lo,hi,"entries",len(cs),"zeros",nz)
        total+=len(cs); zeros+=nz
    for q in [Q(0),Q(1),Q(4,3),Q(2)]:
        check(state(0,0,q)+Q(1,5)==S(-q*(4*q*q+7*q-6)),"identity polynomial")
    check(total==240,"coverage")
    if verbose:print("EXACT independent check PASS:",total-zeros,"positive,",zeros,"zero")
    return total,zeros
if __name__=="__main__": verify()

