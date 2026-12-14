"""Raw product equations, actual filtered dimensions, minimum-weight
equations and nearest-neighbour chain. Rational coefficients, zero weight."""
from fourier import *
import sys
from math import prod
from time import perf_counter as clock

def product_relations(m,d,e,w,special=0):
    if d<2:return
    for u in range(e+1):
        base={}
        for a,b in product(range(m),repeat=2):
            z=list(w);z[a]-=1;z[b]+=1
            g={}
            for k in range(m):
                for s in range(u+1):
                    ij=tuple(sorted(((u-s,a,k),(s,k,b))))
                    update(g,ij,(-1)**s)
            if a==b and not (u%2==0 and u//2<special):
                if a==0:
                    base=g
                    continue
                g=total([g,scaled(base,-1)])
            if not g:continue
            for mon in words(m,d-2,e-u,tuple(z)):
                yield {tuple(sorted(x+mon)):n for x,n in g.items()}

def take_initial(P,its):
    ans=[]
    for p in P:
        l=min(its[y] for y in p)
        ans.append({y:v for y,v in p.items() if its[y]==l})
    return ans

class Ranks:
    def __init__(self,m,V):
        if m>2:
            self.data=orbit_indices(m,V)
            self.V=None
        else:
            self.V=V
    def reset(self):
        if self.V is not None:
            q=Quotient(1,0,0,(0,))
            q.col={x:j for j,x in enumerate(self.V)}
            q.nc=len(self.V)
            self.q=q
        else:self.blocks=[SparseBlock(k,v) for k,v in self.data.items()]
    def add(self,P):
        if self.V is not None:return self.q.add(P)
        return sum(q.n*q.add(q.images(P)) for q in self.blocks)
    def report(self):
        if self.V is not None:return [self.q.summary()]
        return [q.rec() for q in self.blocks]

def test(m,d,e,special,nu):
    t=clock()
    w=(0,)*m
    V=words(m,d,e,w)
    P=list(product_relations(m,d,e,w,special))
    W={x:sum(nu[i] for i,a,b in x if i<len(nu)) for x in V}
    weights=sorted(set(W.values()),reverse=True)
    X=Ranks(m,V)
    X.reset()
    raw=len(V)-X.add(P)
    dims=[]
    for q in weights:
        n=X.add([{x:1} for x in V if W[x]==q])
        dims.append([q,n])
    filtered=X.report()
    X.reset()
    init=len(V)-X.add(take_initial(P,W))
    eq=[]
    for q in weights:
        n=X.add([{x:1} for x in V if W[x]==q])
        eq.append([q,n])
    graded=X.report()
    aux={x:sum(i*i for i,a,b in x) for x in V}
    X.reset()
    chain=len(V)-X.add(take_initial(P,aux))
    X2=X.report()
    check(sum(n for q,n in dims)==raw and sum(n for q,n in eq)==init)
    ok=raw==init==chain and dims==eq
    print('test',m,d,e,special,nu,raw,init,chain,dims,round(clock()-t,3),flush=True)
    if special<=1 and m<=3:check(ok)
    words.cache_clear()
    return dict(m=m,length=d,index=e,zero_scalars=special,weights=nu,
                columns=len(V),rows=len(P),raw=raw,initial=init,chain=chain,
                filtration=dims,prediction=eq,equal=ok,raw_pivots=filtered,
                initial_pivots=graded,chain_pivots=X2)

def run(quick=False):
    out=[]
    for m,d,e in [(2,5,4),(3,4,4)]+([] if quick else [(2,6,5),(3,5,5),(3,6,3)]):
        for sp in (0,1):
            for nu in ((1,),(2,1),(4,2,1),(5,3,1)):
                out.append(test(m,d,e,sp,nu))
    # Countercheck. Setting two scalars to zero introduces an additional relation.
    v=test(2,6,3,2,(1,))
    check(v['raw']==10 and v['initial']==11)
    out.append(v)
    return dict(field='Q',weight='zero',tests=out)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'convex.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')

