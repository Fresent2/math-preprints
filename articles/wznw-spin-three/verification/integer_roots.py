"""Recheck the residual quadratics with exactly scaled integers.
Each derivative denominator is at most (h+1)^2 for admissible core tuples.
The deliberately generous scaling below also covers every signed pair in the box.
"""
from collections import Counter
from math import lcm
from itertools import combinations
from time import perf_counter
from functools import cache
import sys
from jet_roots import lift,stats,word,iroots
from charged_jet import single,pair,repeat,jet

def run(limit,path,out):
    L=6*lcm(*range(1,2*limit+4))**2
    def exact(f):
        @cache
        def value(*x):
            v=f(*x)*L
            assert v.denominator==1
            return int(v)
        return value
    singleL=exact(single);pairL=exact(pair);repL=exact(repeat)
    def coeffs(w):
        v=Counter(w)
        z0=z1=z2=0
        for a,m in v.items():
            n=m*(m-1)//2
            z0+=m*singleL(a)+n*pairL(a,a)
            z1+=m*pairL(1,a)+n*repL(a,1)
            z2+=m*repL(1,a)
        for (a,m),(b,n) in combinations(v.items(),2):
            z0+=m*n*pairL(a,b)+n*(m*(m-1)//2)*repL(a,b)+m*(n*(n-1)//2)*repL(b,a)
        e=sum(map(abs,w))
        return (2*z0-2*e*z1+e*(e+1)*z2,2*z1-(2*e+1)*z2,z2)
    hc=Counter();prev=-1;start=perf_counter();maxd=0
    with open(path,encoding='utf8') as f,open(out,'w',encoding='utf8') as g:
        for row in f:
            h,d,lo,x,y=row.strip().split('\t');h=int(h);d=int(d);lo=int(lo)
            if prev!=h:
                print(h,'begin',hc['isolated']+hc['families'],'hits',hc['hits'],'elapsed',round(perf_counter()-start,1),flush=True)
                prev=h
            assert h<=limit
            u,v=word(x),word(y)
            assert u!=v and 1 not in u and 1 not in v and lo==max(h,sum(map(abs,u)),sum(map(abs,v)))
            coeff=[a-b for a,b in zip(coeffs(u),coeffs(v))]
            if d<0:
                hc['families']+=1
                r=iroots(coeff,lo)
            else:
                hc['isolated']+=1
                r=[d] if sum(z*d**i for i,z in enumerate(coeff))==0 else []
            if r is None:
                hc['all_d']+=1;r=[-1]
            for t in r:
                D=lo if t<0 else t
                a,b=lift(u,D),lift(v,D)
                q,d1,s,c,l,m=stats(a);q1,d2,s1,c1,l1,m1=stats(b)
                assert (q,d1,s,l)==(q1,d2,s1,l1) and d1==D and q==D-h
                assert (c-c1)%18==0 and (6*(m-m1)-8*(c-c1))%108==0
                if hc['hits']<100 or not hc['hits']%587: assert jet(a)==jet(b)
                hc['hits']+=1
                if q==0 and a==tuple(-z for z in reversed(a)) and b==tuple(-z for z in reversed(b)):hc['symmetric']+=1
                maxd=max(D,maxd)
                print(h,t,lo,x,y,sep='\t',file=g)
    print('totals',hc,'maximum d or lower endpoint',maxd,'seconds',round(perf_counter()-start,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),*sys.argv[2:])

