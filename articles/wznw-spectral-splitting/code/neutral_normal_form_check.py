"""Reproduce the diagonal-normal-form and maximal-neutral certificates."""
from neutral_schur import *
import argparse

def normal(N):
    count=0
    for j in range(N+1):
        for p in partitions(j):
            k=kappa(p);z=defaultdict(F)
            for v,a in J(p).items():
                if kappa(v)==k:continue
                for w,b in J(v).items():
                    if kappa(w)==k:z[w]+=F(a*b,k-kappa(v))
            # The following polynomial is a conjectured closed form only.
            exp=F(5,8)*sum(c**3 for c in content(p))+F(6*j+1,8)*sum(content(p))
            assert z.get(p,0)==exp
            assert all(w==p or not a for w,a in z.items());count+=1
        print('neutral grade',j,'checked partitions',len(partitions(j)),'cumulative',count,flush=True)
    print('All compressed matrices diagonal; conjectural content-cube formula agrees at these grades.',flush=True)

def top(N):
    for j in range(N+1):
        d=defaultdict(list)
        for p in partitions(j):d[kappa(p),tau(p)].append(p)
        bad=[];nc=m=0
        for (k,T),ps in d.items():
            if len(ps)<=1:continue
            nc+=1;vals=[]
            for p in ps:
                v=sum(F(a*a,k-kappa(z)) for z,a in J(p).items() if kappa(z)!=k)
                vals.append(v);m+=1
            if len(vals)!=len(set(vals)):bad.append((k,T,ps,vals))
        print(j,'partitions',len(partitions(j)),'groups',nc,'repeated labels',m,'unresolved',len(bad),bad[:1],flush=True)
        if j<=23:assert not bad
        elif j==24:assert len(bad)==1 and bad[0][0:2]==(0,292) and bad[0][3]==[0,0]

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['normal','top']);a.add_argument('N',type=int);a=a.parse_args()
    (normal if a.mode=='normal' else top)(a.N)
