"""Second, smaller rational rank certificates in zero torus weight, m=3,4.
Split each row space by the rational irreducibles of the label permutation group.
The standard S4 representation uses the three contrasts of complementary pairs.
"""
from coefficients import *
from currents import parts
from two_columns import wtdeg,wt
from time import perf_counter
from pathlib import Path

def parity(g):
    return (-1)**sum(g[i]>g[j] for i,j in combinations(range(len(g)),2))

def rep(g,kind):
    if kind=='one':return ((1,),)
    if kind=='sign':return ((parity(g),),)
    if kind=='plane':
        if len(g)==4:
            g=tuple((g[0]^g[i])-1 for i in (1,2,3))
        check(len(g)==3)
        return tuple(tuple(int(g[j]==i)-int(g[2]==i) for j in range(2)) for i in range(2))
    if kind in ('std','std_sign'):
        check(len(g)==4)
        # contrast supported positively on labels 0,j and negatively on their complement
        e=parity(g) if kind=='std_sign' else 1
        return tuple(tuple((0 if i!=(g[0]^g[j]) else e*(1 if 0 in (g[0],g[j]) else -1))
                           for j in (1,2,3)) for i in (1,2,3))
    raise ValueError(kind)

def matmul(A,B):
    return tuple(tuple(sum(x*y for x,y in zip(r,c)) for c in zip(*B)) for r in A)

def perm(g,x):
    return tuple(sorted((u,g[i],g[j]) for u,i,j in x))

def zero_poly(p):
    return {k:v for k,v in p.items() if v}

def reps(m):
    ids=('one','sign','plane')+(('std','std_sign') if m==4 else ())
    G=tuple(permutations(range(m)))
    D={name:{g:rep(g,name) for g in G} for name in ids}
    char={name:[sum(M[i][i] for i in range(len(M))) for M in D[name].values()] for name in ids}
    for name in ids:
        for h,g in product(G,repeat=2):
            check(matmul(D[name][g],D[name][h])==D[name][tuple(g[i] for i in h)])
        for other in ids:
            check(sum(x*y for x,y in zip(char[name],char[other]))==len(G)*int(name==other))
    check(sum(len(d[G[0]])**2 for d in D.values())==len(G))
    return G,D

def orbit_indices(m,V):
    G,D=reps(m)
    data={u:{} for u in D}
    count=0
    for x in V:
        if x in data['one']:continue
        O=defaultdict(list)
        for g in G:O[perm(g,x)].append(g)
        for k,desc in D.items():
            n=len(desc[G[0]])
            for y,L in O.items():
                M=tuple(tuple(sum(desc[g][i][j] for g in L) for j in range(n)) for i in range(n))
                data[k][y]=(count,M)
        count+=1
    return data

class SparseBlock(Quotient):
    def __init__(self,key,data):
        self.key=key
        self.table=[];self.pivs=[];self.sizes=[];self.position={}
        self.nr=0;self.nnz=0;self.rank=0;self.ops=0
        self.data=data
        self.n=len(next(iter(data.values()))[1])
        # A local coordinate for every column of rho(g) sum_H rho(h). Columns can be dependent.
        self.nc=self.n*len({i for i,M in data.values()})
    def convert(self,p):return p
    def images(self,polys):
        seen=set()
        n=self.n
        for p in polys:
            w=[{} for i in range(n)]
            for y,c in p.items():
                b,M=self.data[y]
                for i,row in enumerate(M):
                    for j,z in enumerate(row):
                        if z:update(w[i],b*n+j,c*z)
            for row in w:
                row=primitive(row)
                if not row:continue
                if row[min(row)]<0:row=scaled(row,-1)
                tag=tuple(sorted(row.items()))
                if tag in seen:continue
                seen.add(tag)
                yield row
    def rec(self):
        return dict(rep=self.key,dim=self.n,rank=self.rank,stages=self.sizes,
                    digest=digest(self.pivs),entries=self.nnz)

@cache
def all_minors(m,k,e):
    if k==0:return (((),{():1}),) if not e else ()
    def split(h,n):
        if h==1:yield (n,);return
        for i in range(n+1):
            for a in split(h-1,n-i):yield (i,)+a
    out=[]
    for R,C in product(combinations(range(m),k),repeat=2):
        h=total(minor(R,C,lambda ignored,i,j:letter(I[R.index(i)],i,j)) for I in split(k,e))
        out.append((wt(m,next(iter(h))),h))
    return tuple(out)

def marked_rows(m,d,e,r,a,shape=None):
    from currents import weak_weights
    w=(0,)*m
    def prod(p,S,g,target,prev=None):
        if not S:
            if g==0 and not any(target):yield p
            return
        if not any(k>1 for k in S):
            for t in words(m,len(S),g,target):
                yield {tuple(sorted(t+u)):c for u,c in p.items()}
            return
        k=S[0]
        rest=S[1:]
        for i in range(g+1):
            for j,(u,f) in enumerate(all_minors(m,k,i)):
                # equal exterior factors commute
                if prev and k==prev[0] and (i,j)<prev[1:]:continue
                left=tuple(x-y for x,y in zip(target,u))
                if sum(map(abs,left))>2*sum(min(z,m-z) for z in rest):continue
                yield from prod(times([p,f]),rest,g-i,left,(k,i,j))
    for v in range((e-r)//2+1):
        for ii in weak_weights(r,v):
            p=times([eta(m,j) for j in ii]+[theta(m)]*a)
            S=(1,)*(d-2*r-a) if shape is None else shape
            yield from prod(p,S,e-r-2*v,w)

def sector(m,d,e,all_layers=True):
    time0=perf_counter()
    w=(0,)*m
    V=words(m,d,e,w)
    data=orbit_indices(m,V)
    initial=len(V)
    blocks=[SparseBlock(k,data[k]) for k in data]
    def add(seq):
        L=list(seq)
        return sum(q.n*q.add(q.images(L)) for q in blocks)
    raw=add(relations(m,d,e,w))
    rem=initial-raw
    print('quotient',m,d,e,rem,'rank',raw,'time',round(perf_counter()-time0,2),flush=True)
    marks=[]
    for r in range(min(e,d//2),-1,-1):
        for a in range(min(d-2*r,m),-1,-1):
            hs=[]
            if r==1 or (r and e>=3):
                for S in parts(d-2*r-a,m):
                    val=add(marked_rows(m,d,e,r,a,S))
                    if val:hs.append((S,val))
                rest=0
            elif not a and not r:rest=rem
            else:rest=add(marked_rows(m,d,e,r,a))
            rem-=rest+sum(v for _,v in hs)
            marks.append([r,a,hs,rest])
            if rest or hs:print('stage',r,a,hs,rest,'rest',rem,'time',round(perf_counter()-time0,2),flush=True)
    check(rem==0)
    return dict(m=m,d=d,e=e,columns=initial,raw_rank=raw,dimension=initial-raw,
                marked=marks,blocks=[q.rec() for q in blocks])

def run(quick=False):
    data=[]
    for m,d,e in [(3,5,2),(3,5,3),(3,6,3)]+([] if quick else [(4,6,2)]):
        data.append(sector(m,d,e))
        words.cache_clear()
    return dict(field='Q',split='zero weight under label permutations',cases=data)
if __name__=='__main__':
    import sys
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'fourier.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')
