"""Fourth charged eigenvalue at the regular shift gamma=0.
Signed words: +s denotes x_{-s}, -s denotes z_{-s}. All arithmetic is exact.
Normalization A=3 sum L_{-r} L_r + 2D/(k+2), t=sqrt(2(k+2))/(2ell+1).
"""
from collections import defaultdict,Counter
from math import factorial
from fractions import Fraction as F
from functools import lru_cache
import time

def word(*xs):return tuple(sorted(xs))
def P(w,k):return sum((1 if x>0 else -1)*x**k for x in w)
def B(w,k):return sum(n*(n+1)*x**k for x,n in Counter(w).items())
def e2(w):
    d,S,C,D,E=(P(w,i) for i in range(1,6))
    return (F(-4*E+6*B(w,4)-2*C-6*S*S,4),
            F(5*D-6*B(w,3)+S+6*d*S,3),
            F(-4*C+d-6*d*d+3*B(w,2),6))

@lru_cache(maxsize=70000)
def norm(w):
    out=1
    for x,n in Counter(w).items():out*=abs(x)**n*factorial(n)
    return out

def change(w,remove,add):
    u=list(w)
    for x in remove:u.remove(x)
    return tuple(sorted(u+list(add)))

@lru_cache(maxsize=25000)
def down(w):
    # Terms (r,v,T_r[v,w], F_r[v,w] at gamma=0).
    occ=Counter(w);out=[]
    for x,n in occ.items():
        a=abs(x)
        for r in range(1,a):
            y=x-r if x>0 else x+r
            out.append((r,change(w,(x,),(y,)),a*n,-a*a*(a-r)*n))
        if x>0:
            for y,m in occ.items():
                if y<0:
                    b=-y
                    out.append((a+b,change(w,(x,y),()),a*b*n*m,a*a*b*b*n*m))
    assert len({(r,v) for r,v,t,f in out})==len(out)
    return tuple(out)

def up(w,r):
    for x,n in Counter(w).items():
        yield change(w,(x,),(x+r if x>0 else x-r,)),abs(x)*n
    for s in range(1,r):
        yield change(w,(),(s,s-r)),1

def e4(w,details=False):
    w=word(*w)
    c=P(w,3);nw=norm(w)
    m2=F(0);cross=F(0)
    a=defaultdict(F)
    R12={(s,v):t for s,v,t,_ in down(w)}
    # K[r,s,v] = <v|(T_r T_s+s T_{r+s})|w> in coefficient coordinates.
    K=defaultdict(int)
    for s,v,t,f in down(w):
        nv=norm(v)
        gap=P(v,3)+s**3-c
        m2+=F(t*t*nv,s)
        cross-=3*f*f*nv
        for u,x in up(v,s):a[u]+=F(x*t*gap,s)
        for r,u,y,_ in down(v): K[r,s,u]+=t*y
        for b in range(1,s):K[s-b,b,v]+=b*t
    assert a[w]==e2(w)[0], (w,a[w],e2(w)[0])
    second=F(0);third=F(0);virt=F(0)
    for (r,s,v),x in K.items():
        assert x==K[s,r,v]
        nv=norm(v)
        second+=F(x*x*(P(v,3)+r**3+s**3-c)*nv,2*r*s)
        if (y:=R12.get((r+s,v),0)):
            third+=F(x*y*(P(v,3)+(r+s)**3-c)*nv,r+s)
    for v,x in a.items():
        if v==w or not x:continue
        assert P(v,3)!=c,(w,v,x)
        virt+=F(x*x*norm(v),c-P(v,3))
    contrib=tuple(F(x,nw) for x in (second,third,-m2*a[w],virt,cross))
    if details:return contrib
    return sum(contrib)

pair41=((1,)*17+(3,)*5+(-1,)*5+(-2,)*2,
        (1,)*7+(2,)*10+(3,)*2+(-2,)*4)
pair78=tuple(w+(-1,)*6 for w in ((2,3,11,13,21,22),(1,6,7,17,18,23)))

if __name__=='__main__':
    for pair in (pair41,pair78):
        x,y=map(lambda u:word(*u),pair)
        def summary(w):return (P(w,1),P(w,0),P(w,2),P(w,3),e2(w))
        assert summary(x)==summary(y), (summary(x),summary(y))
        print('common (d,q,S,C,E2)',summary(x),flush=True)
        out=[]
        for w in (x,y):
            T=time.time()
            items=e4(w,True)
            out.append(sum(items))
            print(w,'R2, R13, norm, virtual, cross',*[str(i) for i in items],
                  'total',out[-1],'seconds',round(time.time()-T,3),flush=True)
        print('gap',out[0]-out[1],'per j',18*(P(x,5)-P(y,5)),flush=True)
        assert out[0]!=out[1]
