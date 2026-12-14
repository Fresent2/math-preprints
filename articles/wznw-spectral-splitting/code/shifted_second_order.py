"""Sparse exact Laurent-PBW second order in the shifted charged limit.
Indices (r,t) denote J_{-r}, t=0,1,2 for E,H,F. gamma fixed rational.
No numerical eigensolvers. Only columns reached by low-order operations.
"""
from fractions import Fraction as F
from functools import lru_cache
from collections import defaultdict, Counter
import argparse, time

@lru_cache(None)
def charged(n,q,lo=(1,0)):
    if n==0: return ((),) if q==0 else ()
    if abs(q)>n: return ()
    return tuple(((r,t),)+w for r in range(lo[0],n+1) for t in (0,2) if (r,t)>=lo for w in charged(n-r,q-(1-t),(r,t)))

def moments(w): return sum(r**3 for r,t in w),sum((t-1)*r*r for r,t in w)
def neutral(w): return sum(r for r,t in w if t==1)
def quotient(w): return not w or w[0]!=(0,2)

def add(d,k,v):
    if v:
        d[k]=d.get(k,0)+v
        if not d[k]: del d[k]

def acc(d,e,fac=1,shift=0):
    for (w,i),v in e.items(): add(d,(w,i+shift),v*fac)

class Laurent:
    def __init__(self,g): self.g=F(g)
    @lru_cache(None)
    def J(self,A,w):
        n,t=A
        if n>0 or A==(0,2):
            if not w or A<=w[0]: return {((A,)+w,0):1}
        if not w: return {((),-1):1,((),1):-self.g} if A==(0,1) else {}
        b,tail=w[0],w[1:]; m,s=b; d={}
        for (v,i),c in self.J(A,tail).items():acc(d,self.J(b,v),c,i)
        z,v={(1,0):(2,0),(0,1):(-2,0),(1,2):(-2,2),(2,1):(2,2),(0,2):(1,1),(2,0):(-1,1)}.get((t,s),(0,0))
        if z:acc(d,self.J((n+m,v),tail),z*self.g,1)
        if n+m==0:
            C=-n if (t,s) in [(0,2),(2,0)] else -2*n if t==s==1 else 0
            add(d,(tail,0),C)
        return d
    def applyJ(self,A,d):
        out={}
        for (w,i),c in d.items():acc(out,self.J(A,w),c,i)
        return out
    @lru_cache(None)
    def L(self,n,w):
        # Ltilde=(1+2 gamma^2 u^2)L. Exact Laurent polynomials.
        if not w:
            if n>=0: return {} if n>0 else {((),-2):F(1,4),((),2):-self.g**2/4}
            r=-n;d={}
            acc(d,self.J((r,1),()),F(1,2),-1)
            acc(d,self.J((r,1),()),-self.g/2,1)
            acc(d,self.J((r,0),((0,2),)))
            for j in range(1,r):
                for t,s,c in [(1,1,F(1,4)),(0,2,F(1,2)),(2,0,F(1,2))]: acc(d,self.J((j,t),((r-j,s),)),c)
            return d
        b,tail=w[0],w[1:];d=self.applyJ(b,self.L(n,tail))
        if b[0]:
            v=self.J((b[0]-n,b[1]),tail)
            acc(d,v,b[0]);acc(d,v,2*self.g**2*b[0],2)
        return d
    @lru_cache(None)
    def W1(self,w):
        # W=2 u^2 V. Coefficient u^1 (denominator has no odd term).
        n=sum(r for r,t in w);d={}
        for j in range(1,n+1):
            for (v,i),c in self.L(j,w).items():
                for (z,h),b in self.L(-j,v).items():
                    if i+h==-1 and quotient(z):add(d,z,2*b*c)
        return d
    @lru_cache(None)
    def Dj(self,w,j):
        # Ddisp=4/[3(1+2t^2)] sum_r r^2 C_r.
        n=sum(r for r,t in w);d={}
        for r in range(1,n+1):
            for a,b,c in [(1,1,F(1,3)),(0,2,F(2,3)),(2,0,F(2,3))]:
                for (v,i),f in self.applyJ((r,a),self.J((-r,b),w)).items():
                    if quotient(v) and j>=i and (j-i)%2==0:
                        add(d,v,f*c*r*r*(-2*self.g**2)**((j-i)//2))
        return d
    def delta(self,w):return F(2,3)*sum(r*r*(r+(t-1)*self.g) for r,t in w)
    @lru_cache(None)
    def X1(self,w):return {v:-F(c,neutral(v)) for v,c in self.W1(w).items() if neutral(v)}
    @lru_cache(None)
    def Y1(self,w):return {v:F(c,neutral(w)) for v,c in self.W1(w).items() if not neutral(v)}
    def eff2(self,w,targets=None):
        # D_eff = (I-YX)^-1 (P-YQ) D (I+X), to second order.
        d={}; delta=self.delta(w)
        def put(v,c):
            if not neutral(v) and (targets is None or v in targets):add(d,v,c)
        for v,c in self.Dj(w,2).items():put(v,c)
        for z,x in self.X1(w).items():
            for v,c in self.Dj(z,1).items():put(v,c*x)
            for v,y in self.Y1(z).items():put(v,y*(delta-self.delta(z))*x)
        for z,c in self.Dj(w,1).items():
            if neutral(z):
                for v,y in self.Y1(z).items():put(v,-y*c)
        return d
    def clear(self):
        for method in (self.J,self.L,self.W1,self.Dj,self.X1,self.Y1):method.cache_clear()

def groups(n,q,gamma):
    # Use actual delta, so accidental crossings also detected at chosen gamma.
    d=defaultdict(list)
    for w in charged(n,q):
        C,S=moments(w);d[C+gamma*S].append(w)
    return d

def matrix(calc,ws):
    import sympy as S
    targets=set(ws); cols=[calc.eff2(w,targets) for w in ws]
    return S.Matrix([[cols[j].get(v,0) for j in range(len(ws))] for v in ws])

def run_pair(g):
    calc=Laurent(g);ws=[((1,0),(5,2),(5,2),(7,0)),((1,2),(5,0),(5,0),(7,2))]
    group=groups(18,0,g)[F(594)]
    print('gamma',g,'cluster',len(group),group,flush=True)
    if set(group)!=set(ws):raise ValueError('accidental collision; choose another gamma')
    M=matrix(calc,ws);print('second coefficient',M,flush=True)
    print('discriminant',M.trace()**2-4*M.det(),flush=True)
    calc.clear()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gamma',default='1/101');p.add_argument('--max-grade',type=int,default=0);p.add_argument('--min-grade',type=int,default=11);p.add_argument('--all-weights',action='store_true');args=p.parse_args();g=F(args.gamma)
    if not args.max_grade:run_pair(g)
    else:
        import sympy as S
        for n in range(args.min_grade,args.max_grade+1):
            start=time.time();calc=Laurent(g);num=0;passed=0;roots=0;failed=[];total=0;blocks=0
            for q in (range(-n,n+1) if args.all_weights else [0]):
                gs=groups(n,q,g);total+=sum(map(len,gs.values()));blocks+=bool(gs)
                for delta,ws in gs.items():
                    if len(ws)==1:continue
                    num+=1;M=matrix(calc,ws);P=M.charpoly().as_poly()
                    if P.gcd(P.diff()).degree()==0:passed+=1;roots+=len(ws)
                    else: failed.append((q,str(delta),len(ws),str(P.as_expr()),ws))
                calc.clear()
            print('grade',n,'nonempty blocks',blocks,'charged',total,'clusters',num,'pass',passed,'split roots',roots,'fail',len(failed),'seconds',round(time.time()-start,2),flush=True)
            for x in failed: print('FAILED',x,flush=True)
