"""Independent direct fermionic evaluation of diagonal u^2 jets.
The finite window [-n-2,n+1] contains all movable positions at grade n.
The code uses only integer modular arithmetic or exact Fraction arithmetic.
"""
from fractions import Fraction as F
from itertools import combinations
from collections import defaultdict
from functools import lru_cache
from neutral_schur import partitions,content,kappa,tau,hooks,J
from neutral_quartic import entry,labels
import argparse

PRIME=1000033

def mom(p,k):return sum(c**k for c in content(p))
def candidate(p):
    n=sum(p);return -F(15,32)*mom(p,4)-F(9,4)*mom(p,1)**2+(F(9,8)*n-F(9,32))*mom(p,2)-F(n**3,4)+F(n*n+n,8)

def signed_replace(w,a,b,c,d):
    # a>b and c>d. Descending exterior order. Remove a then b;
    # create d then c. Pair matrix element for J is minus Vandermondes.
    exponent=(w>>(a+1)).bit_count();w^=1<<a
    exponent+=(w>>(b+1)).bit_count();w^=1<<b
    exponent+=(w>>(d+1)).bit_count();w|=1<<d
    exponent+=(w>>(c+1)).bit_count();w|=1<<c
    return w,((-1 if exponent%2==0 else 1)*(a-b)*(c-d))

def bits(p,n):
    L=n+2
    return sum(1<<((p[i] if i<len(p) else 0)-i-1+L) for i in range(L))

def positions(w):
    while w:
        b=w&-w;yield b.bit_length()-1;w^=b

def neighbors(p):
    n=sum(p);L=n+2;v=bits(p,n);occ=list(positions(v));lo=next(i for i in range(2*L) if not ((v>>i)&1));hi=max(occ);out=[]
    for b,a in combinations(occ,2):
        s=a+b
        if s<=2*lo:continue
        for d in range(lo,(s-1)//2+1):
            c=s-d
            if (v>>d)&1 or (v>>c)&1:continue
            w,Jamp=signed_replace(v,a,b,c,d)
            den=a*a+b*b-c*c-d*d
            assert den
            # tau difference = -s_phys*den/2, s_phys=a+b-2L+1
            diff=F(-(s-2*L+1)*den,2);assert diff.denominator==1
            out.append((w,Jamp,den,int(diff),s-2*L+1))
    assert len({x[0] for x in out})==len(out)
    return out

def pair(w,z):
    if (w^z).bit_count()!=4:return 0
    b,a=list(positions(w&~z));d,c=list(positions(z&~w))
    if a+b!=c+d:return 0
    zw,amp=signed_replace(w,a,b,c,d);assert zw==z
    return amp

def coeff(p,prime=None):
    ns=neighbors(p);n=sum(p)
    H4=sum(h**4 for h in hooks(p))
    if prime is None:
        v=[F(a,den) for w,a,den,t,s in ns]
        chi=sum(t*a*a for (w,aa,den,t,s),a in zip(ns,v));W=sum(s*aa*a for (w,aa,den,t,s),a in zip(ns,v))
        for i,(w,*_) in enumerate(ns):
            for j in range(i):
                amp=pair(w,ns[j][0]);chi+=2*amp*v[i]*v[j]
        z=-F(2,15)*(H4-n)+F(3,4)*(chi-W)
    else:
        P=prime;v=[a*pow(den,-1,P)%P for w,a,den,t,s in ns]
        chi=sum(t*a*a for (w,aa,den,t,s),a in zip(ns,v))%P;W=sum(s*aa*a for (w,aa,den,t,s),a in zip(ns,v))%P
        for i,(w,*_) in enumerate(ns):
            for j in range(i):
                amp=pair(w,ns[j][0]);chi=(chi+2*amp*v[i]*v[j])%P
        z=(-2*pow(15,-1,P)*(H4-n)+3*pow(4,-1,P)*(chi-W))%P
    return z,chi,W

def mod(x,P=PRIME):return x.numerator*pow(x.denominator,-1,P)%P

def verify(N=41):
    tested=0;repeated=0;total=0
    for n in range(N+1):
        groups=defaultdict(list)
        for p in partitions(n):groups[labels(p)].append(p)
        total+=len(partitions(n));bad=[];checked=0
        for ps in groups.values():
            if len(ps)<=1:continue
            repeated+=1;vals=[]
            for p in ps:
                z,chi,W=coeff(p,PRIME);assert z==mod(candidate(p));assert (3*chi-W)%PRIME==0
                vals.append(z);checked+=1;tested+=1
            if len(vals)!=len(set(vals)):bad.append((ps,vals))
        print('grade',n,'dimension',len(partitions(n)),'repeated labels tested',checked,'unresolved',len(bad),flush=True)
        if bad:
            for ps,vals in bad:print('unresolved',ps,vals,flush=True)
            if n<N:raise AssertionError('earlier collision')
    print('cumulative partitions',total,'repeated clusters',repeated,'quartic diagonal tests',tested,flush=True)

def cross(N=12):
    count=0
    for n in range(N+1):
        for p in partitions(n):
            z,chi,W=coeff(p);assert z==candidate(p)==entry(p,p),(p,z,candidate(p),entry(p,p));assert 3*chi==W
            count+=1
        print('exact crosscheck grade',n,'cumulative',count,flush=True)

def rows(N=32):
    count=0
    for n in range(N+1):
        for p in partitions(n):
            if len(p)>4:continue
            z,chi,W=coeff(p,PRIME);assert (3*chi-W)%PRIME==0 and z==mod(candidate(p))
            count+=1
        print('four-row check grade',n,'cumulative',count,flush=True)

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('mode',choices=['verify','cross','rows']);pa.add_argument('N',type=int);a=pa.parse_args();globals()[a.mode](a.N)
