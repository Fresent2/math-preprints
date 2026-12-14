"""Pairwise second-order diagonal certificate; exact rational arithmetic.
The pairwise reduction follows from the degree-four normal-order bound.
We also independently test it against the sparse full projected matrix.
"""
from shifted_second_order import *
from itertools import combinations

class Pairwise:
    def __init__(self,g):self.g=F(g);self.cache={}
    def d(self,w):
        w=tuple(sorted(w))
        if w not in self.cache:
            calc=Laurent(self.g);self.cache[w]=calc.eff2(w,{w}).get(w,0);calc.clear()
        return self.cache[w]
    def value(self,w):
        # E(w)=sum single + sum unordered pairs [E(pair)-E(i)-E(j)].
        occ=Counter(w);types=list(occ);v=sum(n*self.d((i,)) for i,n in occ.items())
        for i,n in occ.items():
            if n>1:v+=n*(n-1)//2*(self.d((i,i))-2*self.d((i,)))
        for i,j in combinations(types,2):v+=occ[i]*occ[j]*(self.d((i,j))-self.d((i,))-self.d((j,)))
        return v

def run(g,N,central=True,first=1):
    calc=Pairwise(g);t=time.time();total=0;rep=0;fail=0
    for n in range(first,N+1):
        passed=0;bad=[];count=0;roots=0;size=0
        for q in ([0] if central else range(-n,n+1)):
            gs=groups(n,q,g);size+=sum(map(len,gs.values()))
            for k,ws in gs.items():
                if len(ws)==1:continue
                count+=1;v=[calc.value(w) for w in ws]
                if len(set(v))==len(v):passed+=1;roots+=len(ws)
                else:
                    bad.append((q,k,[(w,e) for w,e in zip(ws,v) if v.count(e)>1]))
        total+=size;rep+=count;fail+=len(bad)
        print('grade',n,'charged',size,'clusters',count,'pass',passed,'split roots',roots,'fail',len(bad),'cached kernels',len(calc.cache),'elapsed',round(time.time()-t,2),flush=True)
        for b in bad[:5]:print('FAILED',b,flush=True)
        if bad:break
    print('total charged',total,'repeated clusters',rep,'failed clusters',fail,flush=True)

def cross(g,N=10):
    calc=Pairwise(g);k=0
    for n in range(N+1):
        direct=Laurent(g)
        for q in range(-n,n+1):
            for key,ws in groups(n,q,g).items():
                assert matrix(direct,ws).is_diagonal() or all(matrix(direct,ws)[i,j]==0 for i in range(len(ws)) for j in range(len(ws)) if moments(ws[i])==moments(ws[j]) and i!=j)
                for w in ws:assert calc.value(w)==direct.eff2(w,{w}).get(w,0),(n,q,w)
                k+=len(ws)
            direct.clear()
        print('pairwise crosscheck grade',n,'cumulative columns',k,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gamma',default='1/1000003');p.add_argument('--max-grade',type=int,default=24);p.add_argument('--min-grade',type=int,default=1);p.add_argument('--all-weights',action='store_true');p.add_argument('--crosscheck',action='store_true');a=p.parse_args();g=F(a.gamma)
    if a.crosscheck:cross(g,a.max_grade)
    else:run(g,a.max_grade,not a.all_weights,a.min_grade)
