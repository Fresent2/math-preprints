"""Independent rational verification of binary, ternary and prime-shift formulas.
python-flint 0.9.0. Uses direct rational series reversion rather than modular Graeffe steps.
"""
from flint import fmpq as Q, fmpq_series as Series, ctx
from math import factorial,comb,isqrt
from fractions import Fraction as F
from pathlib import Path
import argparse

def residue(x,p):
    return x.numerator*pow(x.denominator,-1,p)%p

def sigma(k):
    s=1
    while k:
        if k%3==2:return 0
        if k%3==1:s=-s
        k//=3
    return s

def ternary(n):
    u,j=divmod(n,3)
    if not j:return sigma(u),-1
    if j==1:return -1,-int(u==0)
    w=u
    while w%3==2:w//=3
    return (-1 if w==0 else 1 if w==1 else 0), (0 if w%3 else sigma(w))

def verify(n,save):
    assert 5<=n<=1000
    ctx.cap=n+2
    L=Series([-Q.bernoulli(d+1)/(d*(d+1)) if d%2 else Q(0)
              for d in range(n+1)])
    R=L.exp()
    X=Series([Q(0)]+[R[i]/factorial(i+1) for i in range(n+1)])
    T=X.reversion()
    H=1/T.derivative()
    W2=-H**2*H.derivative().derivative()
    def rat(q):return F(int(q.numerator),int(q.denominator))
    rho=[rat(R[i]) for i in range(n+1)]
    A=[rat(T[i+1])*factorial(i+1) for i in range(n+1)]
    g=[-rat(H[i])*factorial(i) for i in range(n+1)]
    w=[F(-1),F(-1,12)]+[rat(W2[i])*factorial(i) for i in range(n-1)]
    if save:
        with Path(save).open("w",encoding="ascii",newline="\n") as f:
            print("m\trho_m\ta_m\tg_m\tw_m",file=f)
            for i in range(n+1):
                print(i,rho[i],A[i]*(i+1),g[i],w[i],sep="\t",file=f)
    for i in range(1,n+1):
        B,C=ternary(i)
        unit=int(i%2==0 or (i&(i+1))==0)
        sc=(-12)**i*factorial(i)
        assert residue(sc*rho[i],2)==residue(sc*rho[i],3)==1
        assert residue(sc*A[i],2)==residue(sc*g[i],2)==unit
        assert residue(sc*w[i],2)==unit
        assert residue(sc*A[i],3)==B%3 and residue(sc*g[i],3)==C%3
        assert A[i]*g[i]
    print("PASS rational arithmetic, binary and ternary classifications through",n)
    count=primes=0
    for p in range(5,n+3):
        if any(p%d==0 for d in range(2,isqrt(p)+1)):continue
        primes+=1
        for j in range(min(p-2,n-p+3)):
            h=p-2+j
            for left,right in [(A[h],g[j]),(g[h],w[j]),(rho[h],rho[j])]:
                assert residue(2*p*left-right,p)==0,(p,j,left,right)
                count+=1
    print("PASS prime shifts for",primes,"primes,",count,"congruences")

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--order',type=int,default=400)
    cli.add_argument('--out',help="optional TSV file")
    args=cli.parse_args()
    verify(args.order,args.out)

