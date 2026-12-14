"""Additional rational checks, independent from current-algebra character formulas."""
from coefficients import *
from currents import parts
from pathlib import Path

def wt(m,t):
    a=[0]*m
    for u,i,j in t:a[i]+=1;a[j]-=1
    return tuple(a)
def wtdeg(m,p):
    t=next(iter(p))
    return len(t),sum(u for u,a,b in t),wt(m,t)
def deriv(g,mode):
    r={}
    for t,n in g.items():
        for j,(a,i,k) in enumerate(t):
            check(a==0)
            u=t[:j]+t[j+1:]
            if mode=='I':
                if k==i:update(r,u,n)
            elif mode=='J':
                update(r,tuple(sorted(u+((1,i,k),))),n)
            else:raise ValueError(mode)
    return r
def delta(p,q,b):
    return total((times([deriv(p,b),q]),scaled(times([p,deriv(q,b)]),-1)))
def identity(m,k,j,a,r,all_corners=False):
    th=theta(m);ta=eta(m,0)
    check(k+j+a+r>m)
    quotients={}
    n=nz=0
    def minors(k):
        for R in combinations(range(m),k):
            for C in combinations(range(m),k):
                yield minor(R,C)
    for p,q in product(minors(k),minors(j)):
        if not all_corners and wt(m,next(iter(p))+next(iter(q)))!=(0,)*m:continue
        L=scaled(times([th]*a+[ta]*r+[delta(p,q,'J')]),r+1)
        R=scaled(times([th]*(a-1)+[ta]*(r+1)+[delta(p,q,'I')]),-a)
        C=scaled(times([th]*(a-2)+[ta]*(r+1)+[p,q]),a*(a-1)*(k-j))
        row=total((L,R,C))
        if not row:continue
        d,e,w=wtdeg(m,row)
        if w not in quotients:quotients[w]=Quotient(m,d,e,w)
        Q=quotients[w]
        check(not Q.reduce(row),(m,k,j,a,r,w))
        nz+=int(bool(Q.reduce(L)));n+=1
    return dict(m=m,k=k,j=j,a=a,r=r,weights=len(quotients),rows_checked=n,
                left_side_nonzero=nz,rank_digest=digest([Q.summary() for Q in quotients.values()]))

def at_idx(m,k,r):
    for R,C in product(combinations(range(m),k),repeat=2):
        f=minor(R,C)
        if r==1:f=deriv(f,'J')
        yield f

def zero_layers(m,d,logger=None):
    e=2;w=(0,)*m
    th=theta(m);ta=eta(m,0)
    x=Quotient(m,d,e,w,log=logger)
    base=x.summary()
    stages=[]
    def multiples(q):
        l,i,v=wtdeg(m,q)
        for a in words(m,d-l,e-i,tuple(-j for j in v)):
            yield {tuple(sorted(t+a)):c for t,c in q.items()}
    for r in [2,1,0]:
        for a in range(min(d-2*r,m),-1,-1):
            pre=times([ta]*r+[th]*a)
            hs=[]
            if r==1:
                for shape in parts(d-2*r-a,m):
                    if not shape:continue
                    def eqs(shape):
                        # For equal heights the position of the sole derivative is immaterial.
                        for mark in range(len(shape)):
                            if mark and shape[mark]==shape[mark-1]: continue
                            for L in product(*(at_idx(m,k,int(i==mark)) for i,k in enumerate(shape))):
                                if wt(m,sum((next(iter(g)) for g in L),()))==w:yield times((pre,)+L)
                    add=x.add(eqs(shape),logger)
                    if add:hs.append((shape,add))
            if r or a:
                rest=x.add(multiples(pre),logger)
            else:
                rest=x.dim()
            stages.append([r,a,hs,rest])
            print('stage',r,a,hs,rest,flush=True)
    return dict(raw=base,marked=stages,
                successive_ranks_sha256=digest(x.pivs),ops=x.ops)

def run(quick=False):
    ids=[identity(m,k,j,a,r,q) for m,k,j,a,r,q in (
      (2,1,0,1,1,True),(2,1,1,0,1,True),(2,1,0,2,2,True),(3,1,1,1,1,True),
      (3,2,1,0,1,True),(3,1,0,2,1,True),(3,1,1,2,1,False))]
    print('identities',[(u['rows_checked'],u['left_side_nonzero']) for u in ids])
    records=[zero_layers(3,5)]
    if not quick:
        records.append(zero_layers(4,6,lambda *x:print(*x,flush=True)))
    return dict(field='Q',mixed_identity=ids,zero_weight=records)
if __name__=='__main__':
    import sys
    ans=run('--quick' in sys.argv)
    print('digest',digest(ans))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'mixed.json').write_text(json.dumps(ans,indent=1)+'\n',encoding='utf-8')
