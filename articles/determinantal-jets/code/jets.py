"""Positive mode comparisons of actual finite jets over Q, zero torus weight."""
from pathlib import Path
import sys
from fourier import *
from time import perf_counter as clock
def count(m,D,h):
    w=(0,)*m
    st=clock()
    pieces=[]
    ztot=ftot=0
    for d in range(1,D+1):
        e=D-d
        if e>(h-1)*d:continue
        V=[v for v in words(m,d,e,w) if v[-1][0]<h]
        if not V:continue
        f=sum(all(x[0]%2==0 for x in v) for v in V)
        P=list(relations2(m,d,e,w,h))
        rank_data=[]
        if not P:R=0
        elif m>=3 and m<=4:
            data=orbit_indices(m,V)
            R=0
            for k in data:
                q=SparseBlock(k,data[k])
                R+=q.n*q.add(q.images(P))
                rank_data.append(q.rec())
        else:
            q=Quotient(m,0,0,w);q.col={u:i for i,u in enumerate(V)}
            q.nc=len(q.col)
            R=q.add(P)
            rank_data.append(q.summary())
        z=len(V)-R
        pieces.append(dict(length=d,index=e,monomials=len(V),relations=len(P),rank=R,dimension=z,odd_modes=f,blocks=rank_data))
        ztot+=z;ftot+=f
        words.cache_clear()
    print('end',m,D,h,ztot,ftot,ztot-ftot,round(clock()-st,2),flush=True)
    check(ztot==ftot)
    return dict(m=m,mode=D,jet_length=h,dimension=ztot,odd_modes=ftot,pieces=pieces)

def relations2(m,d,e,w,h):
    if d<2:return
    for u in range(min(e+1,h)):
        for a,b in product(range(m),repeat=2):
            z=list(w);z[a]-=1;z[b]+=1
            g={}
            for k in range(m):
                for s in range(u+1):
                    ij=tuple(sorted(((u-s,a,k),(s,k,b))))
                    update(g,ij,(-1)**s)
            if not g:continue
            for mon in words(m,d-2,e-u,tuple(z)):
                if mon and mon[-1][0]>=h:continue
                yield {tuple(sorted(x+mon)):n for x,n in g.items()}

def run(quick=False):
    cases=[(2,9),(3,9),(4,8),(3,10),(4,9)]
    out=[]
    for m,D in cases:
        for h in range(2,D,2):
            if quick and D>8 and m>2 and h>2:continue
            out.append(count(m,D,h))
    return dict(field='Q',weight='zero',tests=out)

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'jets.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')
