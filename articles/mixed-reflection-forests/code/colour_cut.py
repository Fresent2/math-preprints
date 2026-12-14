"""The GT minimum for a colour exchange as a capacitated minimum cut.
No evaluation-module, pattern or auxiliary matrix is constructed.
An optional certificate contains the optimal integral pattern and cut value.
"""
from collections import deque,defaultdict
from functools import lru_cache

class Network:
    # Unit total source capacity (apart from forcing arcs) is O(r^2).
    def __init__(self):
        self.src=0
        self.sink=1
        self.cap=[{},{}]
    def new(self):
        self.cap.append({})
        return len(self.cap)-1
    def link(self,x,y,c):
        if x==y or not c:return
        self.cap[x][y]=self.cap[x].get(y,0)+c
        self.cap[y].setdefault(x,0)
    def flow(self):
        f=0;c=self.cap
        while True:
            pred={self.src:self.src}
            q=deque([self.src])
            while q and self.sink not in pred:
                u=q.popleft()
                for v,w in c[u].items():
                    if w and v not in pred:
                        pred[v]=u;q.append(v)
            if self.sink not in pred:return f,pred.keys()
            x=self.sink;b=None
            while x!=self.src:
                y=pred[x]
                b=c[y][x] if b is None else min(b,c[y][x])
                x=y
            x=self.sink
            while x!=self.src:
                y=pred[x]
                c[y][x]-=b;c[x][y]+=b
                x=y
            f+=b

def cut(alpha,gamma,u,limit=None,certificate=False):
    n=len(alpha)
    assert n==len(gamma)>0
    size=gamma[0]
    levels={0,size+1}
    for j in gamma:levels.update((j,j+1))
    if limit is not None:
        b,z=limit
        assert 0<=b<n-1 and z>=gamma[b+1]
        levels.add(z+1)
    cost=[]
    for h in range(1,n+1):
        for i in range(h):
            a=u+i+1-alpha[h-1]
            d=u+i+1-(alpha[h] if h<n else 0)
            if a<d:
                cost.extend([(h,i,a,1),(h,i,d,-1)])
                levels.update([a,d])
    levels=sorted(j for j in levels if 1<=j<=size)
    G=Network();src=G.src;sink=G.sink
    L=n*(n+1)+1
    sites={}
    def y(h,i,t):
        if t<=0:return src
        if t>size:return sink
        if h==n:return src if gamma[i]>=t else sink
        if limit is not None and h==n-1 and i==limit[0] and t>limit[1]:return sink
        k=(h,i,t)
        if k not in sites:sites[k]=G.new()
        return sites[k]
    for h in range(1,n):
        for i in range(h):
            prev=src
            for t in levels:
                m=y(h,i,t)
                G.link(m,prev,L)
                G.link(m,y(h+1,i,t),L)
                G.link(y(h+1,i+1,t),m,L)
                prev=m
    base=0
    for h,i,j,c in cost:
        m=y(h,i,j)
        if c>0:G.link(m,sink,1)
        else:
            base-=1
            G.link(src,m,1)
    f,S=G.flow()
    val=f+base
    assert 0<=val<=len(cost)//2
    if not certificate:return val
    P=tuple(tuple(max([0]+[j for j in levels if y(h,i,j) in S]) for i in range(h)) for h in range(1,n+1))
    assert P[-1]==gamma
    assert all(q[i]>=x>=q[i+1] for p,q in zip(P,P[1:]) for i,x in enumerate(p))
    if limit is not None:assert P[-2][limit[0]]<=limit[1]
    assert sum(c for h,i,j,c in cost if P[h-1][i]>=j)==val
    return dict(minimum=val,pattern=P,vertices=len(G.cap),maxflow=f,constant=base)

@lru_cache(None)
def colour_pass(alpha,gamma,u,b,k):
    a=cut(alpha,gamma,u)
    d=a if b==len(alpha)-1 else cut(alpha,gamma,u,(b,gamma[b]-k))
    return a,d

