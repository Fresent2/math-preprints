"""Ordered exterior columns with any internal divisibilities. Integer character check."""
from coefficients import *
from currents import parts
from pathlib import Path
from math import comb,prod
from time import perf_counter

def convolve(a,b,top):
    y=[0]*(top+1)
    for i,u in enumerate(a):
        if i>top:break
        if u:
            for j,v in enumerate(b[:top-i+1]):y[i+j]+=u*v
    return tuple(y)

@cache
def gauss(n,k):
    if k in (0,n):return (1,)
    l=list(gauss(n-1,k));r=[0]*(n-k)+list(gauss(n-1,k-1))
    for i,x in enumerate(l):r[i]+=x
    return tuple(r)

@cache
def local(lam,t,wt):
    """q-Whittaker via branching, in a single weight or at all variables 1."""
    m=len(lam);h=sum(lam)
    if wt is not None:
        if len(wt)!=m or h!=sum(wt) or max(wt)>lam[0] or min(wt)<lam[-1]:return (0,)
    if m==1:return (1,)
    y=[0]*(t+1)
    for nu in product(*(range(b,a+1) for a,b in zip(lam,lam[1:]))):
        if wt is not None and sum(nu)!=h-wt[-1]:continue
        z=local(nu,t,None if wt is None else wt[:-1])
        if not any(z):continue
        for i,x in enumerate(nu):z=convolve(z,gauss(lam[i]-lam[i+1],lam[i]-x),t)
        for i,b in enumerate(z):y[i]+=b
    return tuple(y)

def shrink(a,b,c=1):
    return [x-c*y for x,y in zip(a,b)]

def prefixes(B):
    return tuple(sum(B[:i]) for i in range(len(B)+1))

def above(C,B):
    return all(x>=y for x,y in zip(C,B))

def doubled(m,n):
    return n+(0,)*(m-2*len(n))+tuple(-a for a in reversed(n))

def spectrum(m,k,t,wt):
    a=tuple(min(l,m-l) for l in k)
    b=max(a,default=0)
    n=tuple(sum(u>=j for u in a) for j in range(1,b+1))
    # Prefix order. Elements above B have smaller Demazure modules.
    out={}
    dims={}
    for B in product([1,0],repeat=b):
        u=tuple(v-j for v,j in zip(n,B))
        if u!=tuple(sorted(u,reverse=True)):continue
        mu=doubled(m,u)
        shift=sum((2*x-1)*y for x,y in zip(n,B))
        f=mu[0]
        lam=tuple(x+f for x in mu)
        qwt=None if wt is None else tuple(x+f for x in wt)
        val=([0]*shift+list(local(lam,t-shift,qwt))+[0]*(t+1))[:t+1] if t>=shift else [0]*max(t+1,1)
        d=prod(comb(m,i)**(mu[i-1]-mu[i]) for i in range(1,m))
        P=prefixes(B)
        for C,z in out.items():
            if above(C,P):
                val=shrink(val,z)
                d-=dims[C]
        check(min(val)>=0 and d>=0,(m,k,t,B,val,d))
        out[P]=val;dims[P]=d
    for h in a:
        src=list(a);src.remove(h)
        for j in range(h+1):
            rhs=comb(m,h-j)**2 * prod(comb(m,u)**2 for u in src)
            check(rhs==sum(d for P,d in dims.items() if P[h]>=j),(m,k,h,j,rhs))
    return out,dims

def character(m,d,t,wt=None):
    """Return coefficient arrays up to index t for every theta layer a."""
    y={}
    for a in range(min(m,d)+1):
        tot=[0]*(t+1)
        for k in parts(d-a,m):
            delta=sum(max(0,u+v-m) for u in k for v in k)
            T=[max(0,2*l+a-m)-max(0,2*l-m) for l in k]
            if delta>t:continue
            out,dims=spectrum(m,k,t,wt)
            val=[0]*(t+1)
            for P,z in out.items():
                h=delta+sum(max(0,r-P[min(l,m-l)]) for l,r in zip(k,T))
                for i in range(h,t+1):val[i]+=z[i-h]
            for n in Counter(k).values():
                for l in range(1,n+1):
                    for i in range(l,t+1):val[i]+=val[i-l]
            tot=shrink(tot,val,-1)
        y[a]=tot
    return y

def multiples(m,d,e,w,p):
    s=next(iter(p));v=len(s);j=sum(l[0] for l in s)
    if v>d or j>e:return
    for u in words(m,d-v,e-j,w):
        yield {tuple(sorted(t+u)):a for t,a in p.items()}

def residual(m,d,e,w,a):
    def extra():
        for j in range((e+1)//2):
            yield from multiples(m,d,e,w,eta(m,j))
        if a:yield from multiples(m,d,e,w,times([theta(m)]*a))
    return Quotient(m,d,e,w,extra=extra()).summary()

def test(m,d,e,w,cutoff):
    y=character(m,d,e,w)
    rhs=sum(v[e] for a,v in y.items() if not cutoff or a<cutoff)
    out=residual(m,d,e,w,cutoff)
    check(rhs==out['dimension'],(m,d,e,w,cutoff,rhs,out,y))
    out.update(theta_limit=cutoff or None,prediction_by_theta=[v[e] for v in y.values()])
    return out

def run(quick=False):
    records=[]
    for m,N in ((1,9),(2,9 if quick else 11),(3,7 if quick else 9),(4,6 if quick else 7)):
        t0=perf_counter()
        for h in range(1,N+1):
            for d in range(1,h+1):
                e=h-d
                w=(0,)*m
                cuts=[0] if e==0 or h<=m+2 else [0]+list(range(1,min(m,d)+1))
                if m==3 and h==9:cuts=[0]
                for c in cuts:records.append(test(m,d,e,w,c))
                if m>1 and h<=min(N,7) and e>0:
                    u=(1,)+(0,)*(m-2)+(-1,)
                    records.append(test(m,d,e,u,0))
                words.cache_clear()
        print(m,N,'mode complete',len(records),'rational tests',round(perf_counter()-t0,3),flush=True)
    more=[]
    for m,k in ((2,(2,1,1,1)),(5,(4,3,2,1,1)),(6,(5,4,3,2,2,1)),(8,(7,6,5,4,3,2,1)),
                (12,(11,10,9,8,7,6,5,4,3,2,1))):
        # Multidivision ranks only. No enumeration of equations in these sizes.
        z,dims=spectrum(m,k,-1,(0,)*m)
        more.append([m,k,[[list(p),d] for p,d in dims.items()]])
    return dict(field='Q',tests=records,rank_identities_only=more)

if __name__=='__main__':
    import sys
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'demazure.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')
