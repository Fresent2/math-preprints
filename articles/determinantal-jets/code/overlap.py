"""Test the many-overlap congruences against unradicalized coefficient matrices."""
from coefficients import *
from two_columns import wt
from demazure import multiples
from pathlib import Path
from time import perf_counter

def block(m,u,v,b,R,H,T,C,use_L=False):
    # upper-left derivative block; rows R,H and columns T,C
    def co(i,j):
        if i<len(R) and j<len(T):
            a,b=R[i],T[j]
            if not use_L:return letter(1,a,b)
            return total(times([letter(0,a,k),letter(1,k,b)]) for k in range(m))
        if i<len(R):return letter(0,R[i],C[j-len(T)])
        if j<len(T):return letter(0,H[i-len(R)],T[j])
        return {}
    size=u+v+b
    return minor(range(size),range(size),lambda _,i,j:co(i,j))

def cases(m,u,v,b,a,p,use_L=False,wanted=None):
    rng=range(m)
    for R,H,T,C in product(*(combinations(rng,s) for s in (u+b,v,v+b,u))):
        if wanted is not None:
            base=tuple(R)+tuple(H);end=tuple(T)+tuple(C)
            if any(base.count(i)-end.count(i)!=wanted[i] for i in rng):continue
        f=block(m,u,v,b,R,H,T,C,use_L)
        if f:yield times([theta(m)]*a+[eta(m,0)]*p+[f])

def case(m,u,v,b,a,p,L=False,mode='zero',limit=None):
    w0=(0,)*m if mode=='zero' else None
    valid=a+u+v+b+p+int(L)*b>m
    Q={}
    n=0;raw=0;res=0
    for f in cases(m,u,v,b,a,p,L,w0):
        wd=next(iter(f))
        w=wt(m,wd)
        d=len(wd)
        e=sum(x[0] for x in wd)
        if w not in Q:
            x=Quotient(m,d,e,w)
            y=Quotient(m,d,e,w,extra=multiples(m,d,e,w,times([eta(m,0)]*(p+1))))
            Q[w]=x,y
        x,y=Q[w]
        if x.reduce(f):raw+=1
        if y.reduce(f):res+=1
        n+=1
        if limit and n>=limit:break
    check(n and (res==0 if valid else res>0),(m,u,v,b,a,p,L,n,res))
    out=dict(m=m,u=u,v=v,b=b,a=a,p=p,insert_L=L,threshold=valid,
             checked=n,weights=len(Q),before=raw,after=res,
             quotient_certificates=digest([[x.summary(),y.summary()] for x,y in Q.values()]))
    words.cache_clear()
    print((m,u,v,b,a,p,L),n,raw,res,flush=True)
    return out

def run(quick=False):
    t0=perf_counter()
    cases0=[(2,0,0,1,0,1,False,'all'), # equality in the excluded borderline d+a+p=m
            (2,0,0,1,1,1,False,'all'),
            (2,0,0,2,0,1,False,'all'),
            (2,0,0,2,1,0,False,'all'),
            (2,1,0,1,0,1,False,'all'),
            (3,0,0,2,0,1),
            (3,0,0,2,1,1),
            (3,0,0,2,2,0),
            (3,1,0,1,1,1),
            (3,0,1,1,1,1),
            (3,0,0,2,0,0,True)]
    if not quick:
        cases0 += [(3,1,0,2,0,1),(3,0,0,3,0,1),
                   (2,0,0,1,0,2,False,'all'),
                   (3,0,0,1,1,2),(3,0,0,1,0,2),
                   (4,0,0,2,2,0), (4,1,1,1,2,0)]
    z=[case(*d) for d in cases0]
    print('checked',len(z),round(perf_counter()-t0,3))
    return dict(field='Q',tests=z)

if __name__=='__main__':
    import sys
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'overlap.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')
