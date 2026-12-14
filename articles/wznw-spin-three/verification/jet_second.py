"""Rational H^(-2) coefficient via one column, using the charged Virasoro modes.
Requires jet_roots.py and charged_jet.py, no CAS.  Light enough for a laptop.
"""
from math import lcm, prod, factorial
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache,cache
from itertools import combinations
from time import perf_counter
import sys
from jet_roots import stats,word,lift,jet
@lru_cache(maxsize=15000)
def gram(w):
    return prod(abs(a)**n*factorial(n) for a,n in Counter(w).items())
def lower(w):
    m=Counter(w)
    for a,n in m.items():
        x=list(w);x.remove(a)
        for r in range(1,abs(a)):
            b=a-r if a>0 else a+r
            yield r,tuple(sorted(x+[b])),abs(a)*n
        if a>0:
            for b,k in m.items():
                if b<0:
                    y=x.copy();y.remove(b)
                    yield a-b,tuple(y),(-a*b)*n*k
def raise_(w,r):
    for a,n in Counter(w).items():
        x=list(w);x.remove(a);x.append(a+r if a>0 else a-r)
        yield tuple(sorted(x)),abs(a)*n
    for b in range(1,r):
        yield tuple(sorted(w+(b,b-r))),1
def column(w):
    y=defaultdict(int)
    for r,v,k in lower(w):
        for z,l in raise_(v,r):y[z]-=2*k*l
    d=sum(map(abs,w))
    y[w]+=(d-sum(abs(i)**3 for i in w))//3-d*d
    return y
@cache
def compute(w):
    q,d,s,c,_,b=stats(w)
    y=column(w);d0=y.pop(w)
    assert 3*d0==d-4*c-6*d*d+3*b
    t=defaultdict(int)
    den=2*lcm(*range(1,2*d+1))**2
    num=0; ortho=0
    for v,k in y.items():
        gap=sum(a*abs(a) for a in v)-s
        assert gap and den%gap==0
        z=k*(den//gap)
        norm=gram(v)
        ortho+=norm*z*k
        num+=norm*z*z*((d-sum(abs(a)**3 for a in v))//3-d*d-d0)
        for r,x,a in lower(v):t[(r,x)]+=a*z
    assert F(ortho,den*gram(w))==jet(w)
    num-=2*sum(gram(x)*v*v for (r,x),v in t.items())
    return F(num,gram(w)*den**2)
def run(path,out):
    start=perf_counter();prev=-1;bad=[]
    with open(path,encoding='utf8') as f, open(out,'w',encoding='utf8') as g:
        print('row','h','d','tau2_difference',sep='\t',file=g)
        for i,r in enumerate(f,1):
            h,d,lo,x,y=r.strip().split('\t');d=int(d);h=int(h)
            assert d>=int(lo)
            if prev!=h:
                print('h',h,'row',i,'words cached',compute.cache_info().currsize,'seconds',round(perf_counter()-start,1),flush=True)
                prev=h
            a,b=lift(word(x),d),lift(word(y),d)
            gap=compute(a)-compute(b)
            print(i,h,d,gap,file=g,sep='\t')
            if not gap:bad.append(i)
    print('total',i,'words',compute.cache_info().currsize,'seconds',round(perf_counter()-start,2),'unresolved rows',bad)
    assert not bad
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
