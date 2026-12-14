"""Uniform all-grade edge certificate: n-|q| <= 9.
The stable-pattern comparison is independent of grade. Only the single
persistent charged pair at defect 9 uses the Stage VI two-body formula.
"""
from fractions import Fraction as F
from functools import lru_cache
from collections import defaultdict
from charged_pairwise import Pairwise
from neutral_schur import partitions,kappa,tau

GAMMA=F(1,1009)

@lru_cache(None)
def patterns(m,lo=(1,0)):
    if m==0:return ((),)
    return tuple(((r,t),)+w for r in range(lo[0],m+2) for t in (0,2)
                 if (r,t)>=lo and 0<r-1+t<=m for w in patterns(m-(r-1+t),(r,t)))

def normalized_moments(w):
    return sum(r**3-r for r,t in w),sum((t-1)*r*r+r for r,t in w)

A=((1,2),(1,2),(2,0),(5,0))
B=((2,2),(4,0),(4,0))

def run():
    for sign in (1,-1):
        for m in range(10):
            charged_groups=defaultdict(list)
            for w in patterns(m):
                C,S=normalized_moments(w)
                charged_groups[1009*C+sign*S].append(w)
            collisions=[v for v in charged_groups.values() if len(v)>1]
            assert collisions==([[A,B]] if m==9 else []),(m,sign,collisions)
            count=0
            for j in range(1,m+1):
                labels=set()
                for w in patterns(m-j):
                    C,S=normalized_moments(w)
                    for part in partitions(j):
                        key=(kappa(part),4*1009*C+4*sign*S+27*1009*tau(part))
                        assert key not in labels,(m,j,sign,w,part,key)
                        labels.add(key);count+=1
            print('sign',sign,'defect',m,'charged patterns',len(patterns(m)),
                  'charged collisions',len(collisions),'positive-neutral labels',count,flush=True)
        calc=Pairwise(GAMMA)
        def word(R,n):
            assert n>=sum(r for r,t in R)
            return tuple(sorted(tuple((r,t if sign==1 else 2-t) for r,t in R)+
                                ((1,0 if sign==1 else 2),)*(n-sum(r for r,t in R))))
        def difference(n):return calc.value(word(A,n))-calc.value(word(B,n))
        d10,d11,d12,d13=map(difference,(10,11,12,13))
        # Each is a polynomial of degree <= 2 in n, by the two-body theorem.
        # Their quadratic coefficient cancels (same spectator mode), so affine.
        b=d11-d10;a=d10-10*b
        assert d12==a+12*b and d13==a+13*b
        root=-a/b
        assert root.denominator!=1
        print('sign',sign,'difference',b,'* n +',a,'only zero',root,'not integral',flush=True)
    print('PASS: all n, both edges, defect <= 9; empty or absent patterns omitted.',flush=True)
if __name__=='__main__':run()
