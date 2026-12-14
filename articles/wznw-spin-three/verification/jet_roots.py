"""Exact integral-root test of the quadratic in the common charged grade d."""
from charged_jet import jet_poly,jet,sign,F,Counter
from math import isqrt,lcm
import sys
def iroots(p,lo):
    den=lcm(*(v.denominator for v in p))
    c,b,a=(int(v*den) for v in p)
    if not a:
        if not b:return None if not c else []
        return [-c//b] if c%b==0 and -c//b>=lo else []
    disc=b*b-4*a*c
    if disc<0:return []
    r=isqrt(disc)
    if r*r!=disc:return []
    return sorted({x//(2*a) for x in [-b+r,-b-r] if x%(2*a)==0 and x//(2*a)>=lo})
def word(t):return tuple(sorted(int(x) for x in t.split(',') if x))
def lift(x,d):
    k=d-sum(map(abs,x)); assert k>=0
    return tuple(sorted(x+(1,)*k))
def stats(x):
    m=Counter(x)
    D=sum(map(abs,x))
    S=sum(abs(a)*a for a in x)
    C=sum(abs(a)**3 for a in x)
    T=5*sum(abs(a)*a**3 for a in x)-6*sum(a**3*n*(n+1) for a,n in m.items())
    B=sum(a*a*n*(n+1) for a,n in m.items())
    return sum(map(sign,x)),D,S,C,T,B
def run(path,out):
    ls=Counter();mx=0
    with open(path,encoding='utf8') as f,open(out,'w',encoding='utf8') as g:
        for row in f:
            h,d,lo,x,y=row.strip().split('\t'); h=int(h);d=int(d);lo=int(lo)
            u,v=word(x),word(y)
            assert u!=v and 1 not in u and 1 not in v and lo==max(h,sum(map(abs,u)),sum(map(abs,v)))
            if d<0:
                r=iroots([a-b for a,b in zip(jet_poly(u),jet_poly(v))],lo)
                ls['families']+=1
            else:
                r=[d] if jet(lift(u,d))==jet(lift(v,d)) else []
                ls['isolated']+=1
            if r is None:
                ls['all_d']+=1
                r=[-1]
            for t in r:
                D=lo if t<0 else t
                a,b=lift(u,D),lift(v,D)
                q,d1,s,c,l,m=stats(a)
                q1,d2,s1,c1,l1,m1=stats(b)
                assert (q,d1,s,l)==(q1,d2,s1,l1) and d1==D and q==D-h
                assert (c-c1)%18==0 and (6*(m-m1)-8*(c-c1))%108==0
                assert jet(a)==jet(b)
                ls['hits']+=1
                if q==0 and a==tuple(-z for z in reversed(a)) and b==tuple(-z for z in reversed(b)):ls['symmetric']+=1
                mx=max(mx,D)
                print(h,t,lo,x,y,sep='\t',file=g)
    print(path,ls,'max d or lower endpoint',mx)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])

