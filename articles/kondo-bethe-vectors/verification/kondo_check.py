"""Rational PBW tests for the multisite Kondo and positive-mode formulae.
No Bethe-vector weight-function identity is used to build a state.
One may run just python src/kondo_check.py. Needs Python 3.10+.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations,combinations_with_replacement
from collections import defaultdict
from math import prod
from time import monotonic

def total(*pairs):
    out=defaultdict(F)
    for factor,d in pairs:
        for vec,x in d.items():
            out[vec]+=factor*x
    return {w:x for w,x in out.items() if x}

def lie(r,s,k):
    i,a=r; j,b=s
    if a==b:
        if a=='h' and i+j==0 and i:yield None,2*i*k
    elif a=='h':
        yield (i+j,b),2 if b=='e' else -2
    elif b=='h':
        yield (i+j,a),2 if a=='f' else -2
    else:
        yield (i+j,'h'),1 if a=='e' else -1
        if i+j==0 and i:yield None,i*k

class Verma:
    def __init__(self,l,k):
        self.l=l;self.k=k
    @lru_cache(None)
    def act(self,a,w):
        if not w:
            if a[0]<0 or a==(0,'f'):return {(a,):F(1)}
            if a==(0,'h'):return {():self.l} if self.l else {}
            return {}
        r,*tail=w;tail=tuple(tail)
        if a<=r and (a[0]<0 or a==(0,'f')): return {(a,)+w:F(1)}
        # r (a tail) + [a,r] tail, sort the left factor again
        out=total(*[(x,self.act(r,v)) for v,x in self.act(a,tail).items()])
        return total((1,out),*((c,self.act(b,tail) if b else {tail:F(1)}) for b,c in lie(a,r,self.k)))

def solve(matrix,rhs):
    n=len(rhs); a=[row+[v] for row,v in zip(matrix,rhs)]
    for i in range(n):
        assert a[i][i]
        a[i]=[x/a[i][i] for x in a[i]]
        for j in range(n):
            if i!=j:a[j]=[x-a[j][i]*y for x,y in zip(a[j],a[i])]
    return [row[-1] for row in a]

def on_shell(t,sigma,z,chi):
    def solve_color(sign,seed):
        indices=[j for j,x in enumerate(sigma) if x==sign]
        n=len(indices);assert n<=len(z)
        mat=[[1/(t[i]-a) for a in z] for i in indices]
        rhs=[(chi if sign==-1 else 0)+sum(2*sign*u/(t[i]-t[j]) for j,u in enumerate(sigma) if j!=i) for i in indices]
        free=[F(seed+j,11) for j in range(len(z)-n)]
        return solve([row[:n] for row in mat],[v-sum(x*y for x,y in zip(row[n:],free)) for row,v in zip(mat,rhs)])+free
    ls=solve_color(1,5); ds=solve_color(-1,13)
    return ls,[l+d for l,d in zip(ls,ds)]

def test(ts,sigma,zs,cc):
    start=monotonic()
    t=list(map(F,ts)); z=list(map(F,zs)); chi=F(cc)
    n=sigma.count(-1);m=len(t);sites=len(z)
    ls,ks=on_shell(t,sigma,z,chi)
    for i,u in enumerate(sigma):
        assert sum((l if u==1 else k-l)/(t[i]-a) for a,l,k in zip(z,ls,ks))-sum(2*u*v/(t[i]-t[j]) for j,v in enumerate(sigma) if i!=j)==(chi if u==-1 else 0)
    vsets=[Verma(l,k) for l,k in zip(ls,ks)]
    def op(i,x,w,site=None):
        out=defaultdict(F)
        for j in (range(sites) if site is None else [site]):
            for state,a in w.items():
                for f,b in vsets[j].act((i,x),state[j]).items():
                    out[state[:j]+(f,)+state[j+1:]]+=a*b
        return {w:x for w,x in out.items() if x}
    vac={((),)*sites:F(1)}
    def bethe(ii):
        out=defaultdict(F)
        for p in permutations(ii):
            for loc in combinations_with_replacement(range(sites),len(ii)):
                v=vac; r=F(1)
                for j in range(len(p)-1,-1,-1):
                    i=p[j];a=loc[j];r/= t[i]-(t[p[j+1]] if j+1<len(p) and loc[j+1]==a else z[a])
                    v=op(*((0,'f') if sigma[i]==1 else (-1,'e')),v,a)
                for v1,x in v.items():out[v1]+=r*x
        return {w:x for w,x in out.items() if x}
    psi=bethe(range(m)); assert psi and not op(0,'e',psi)
    beta=total(*[(1,bethe(tuple(j for j in range(m) if j!=i))) for i,u in enumerate(sigma) if u==1])
    assert not op(0,'e',beta)
    spin=sum(ls)/2-sum(sigma)
    cost=chi*(sum(u*x for u,x in zip(sigma,t))-sum(a*l/2 for a,l in zip(z,ls)))/2
    def X3(psi):
        terms=[(-chi*a/4,op(0,'h',psi,j)) for j,a in enumerate(z)]
        for r in range(1,n+1):
            terms += [(F(1,2*r),op(-r,'f',op(r,'e',psi))),(-F(1,2*r),op(-r,'e',op(r,'f',psi)))]
        return total(*terms)
    Z=X3(psi)
    assert not total((1,Z),(-cost,psi),(chi/2,op(0,'f',beta)))
    Kpsi=total((spin+1,Z),(-F(1,2),op(0,'f',op(0,'e',Z))))
    assert not total((1,Kpsi),(-(spin+1)*cost,psi))
    if chi and n: assert total((1,Kpsi),((spin+1)*cost,psi))
    # Independent fundamental-loop calculation of A_i. A subset determines
    # its loop exponent, so the two-by-two coefficients need no loop variable.
    unit=(1,0,0,1); zero=(0,0,0,0)
    e=(0,1,0,0); f=(0,0,1,0)
    matrices=[f if x==1 else e for x in sigma]
    def mm(P,Q):
        a,b,c,d=P;u,v,w,x=Q
        return a*u+b*w,a*v+b*x,c*u+d*w,c*v+d*x
    def adj(P):
        a,b,c,d=P;return d,-b,-c,a
    def add(P,Q,scale=1):
        return tuple(u+scale*v for u,v in zip(P,Q))
    def subsets(S):
        T=S
        while True:
            yield T
            if not T:break
            T=(T-1)&S
    def members(S):return [i for i in range(m) if S>>i&1]
    @lru_cache(None)
    def gi(i,S):
        if not S:return unit
        res=zero
        for j in members(S):
            res=add(res,mm(gi(j,S^(1<<j)),matrices[j]),1/(t[j]-t[i]))
        return res
    @lru_cache(None)
    def A(i,S):
        if not S>>i&1:return zero
        U=S^(1<<i);res=zero
        for T in subsets(U):
            res=add(res,mm(mm(gi(i,T),matrices[i]),adj(gi(i,U^T))))
        assert res[0]+res[3]==0
        return res
    @lru_cache(None)
    def rem(S):
        return bethe(members(((1<<m)-1)^S))
    def apply_L(s):
        parts=[]
        for a,k in enumerate(ks):
            def two(i,u,j,w):return op(i,u,op(j,w,psi,a),a)
            if k==-2:return None
            for i in range(-n,s):
                j=s-i
                denom=(k+2)*(1 if i<=0 else 2)
                for u,w,factor in [('e','f',1),('f','e',1),('h','h',F(1,2))]:
                    parts.append((factor/denom,two(i,u,j,w)))
        return total(*parts)
    def direct_curr(s,x):
        return op(s,x,psi)
    current=defaultdict(list);vir=defaultdict(list)
    for S in range(1,1<<m):
        ids=members(S);r=sum(sigma[i]==-1 for i in ids)
        if not r:continue
        mat=zero
        for i in ids:
            if sigma[i]==-1:mat=add(mat,A(i,S))
        for x,c in [('e',mat[2]),('f',mat[1]),('h',mat[0]*2)]:
            if c:current[r,x].append((chi*c,rem(S)))
        if len(ids)!=2*r:continue
        v=0
        for T in subsets(S):
            for i in members(T):
                if sigma[i]!=-1:continue
                for j in members(S^T):
                    if sigma[j]!=1:continue
                    M=mm(A(i,T),A(j,S^T))
                    v+=2*(M[0]+M[3])/(t[i]-t[j])**2
        if v:vir[r].append((v,rem(S)))
    for r in range(1,n+1):
        for x in 'efh':
            assert direct_curr(r,x)==total(*current[r,x]),(r,x)
        lv=apply_L(r)
        if lv is not None:assert lv==total(*vir[r]),(r,lv,total(*vir[r]))


    print('PASS',sites,'sites,',n,'affine,',m-n,'finite, twist',chi,'terms',len(psi),'spin',spin,'eigenvalue',(spin+1)*cost,'seconds',round(monotonic()-start,3),flush=True)
    Verma.act.cache_clear()

if __name__=='__main__':
    test([3],[-1],[0],1)
    test([-2],[-1],[0],-2)
    test([3,7],[-1,1],[0],1)
    test([2,5,11],[-1,1,-1],[-2,1],-2)
    test([2,5,11,19],[-1,1,-1,1],[-2,1],1)
    test([2,5,11,19],[-1,1,-1,1],[-2,1],0)
    test([3,5,9,16,23],[-1,1,1,-1,-1],[-4,0,1],F(7,3))
    print('Direct Kondo, all positive currents and Sugawara tests PASS.')
    print('All on-shell examples constructed by rational Cauchy interpolation.')

