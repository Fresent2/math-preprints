"""Exploratory finite cutoff search for reflection-odd bilinear/cubic commuting operator."""
import numpy as np
from perturb import Jets,basis
from certify import rref,null,mm
import sys
p=100003; a=2

def run(N):
 terms=[]
 for r in range(1,N+1): terms.append(('B',r))
 for i in range(-N,N+1):
  if not i:continue
  for j in range(i+1,N+1):
   if not j or not i+j:continue
   k=-i-j
   if sum(max(0,r) for r in (i,j,k))<=N: terms.append(('C',i,j))
 print('terms',len(terms),flush=True)
 rows=[]
 for n in range(1,N+1):
  for q in [0]:
   jet=Jets(a,0,p);bs,mat=jet.block(n,n-q);A=np.array(mat[0].tolist(),dtype=np.int64);d=len(bs);ids={w:i for i,w in enumerate(bs)}
   if d<2:continue
   comm=[]
   for tr in terms:
    if tr[0]=='B':r=tr[1]; modes=[(-r,0),(r,2)];modes2=[(-r,2),(r,0)]
    else:
     _,i,j=tr;k=-i-j;modes=[(i,0),(j,2),(k,1)];modes2=[(i,2),(j,0),(k,1)]
    if sum(max(0,r) for r,t in modes)>n:
     comm.append(np.zeros(d*d,dtype=np.int64));continue
    O=np.zeros_like(A)
    for col,w in enumerate(bs):
     for sign,ms in [(1,modes),(-1,modes2)]:
      v={w:jet.o}
      for r,t in sorted(ms,reverse=True):v=jet.applyJ((-r,t),v)
      for u,c in v.items():O[ids[u],col]=(O[ids[u],col]+sign*c[0])%p
    comm.append(((mm(A,O,p)-mm(O,A,p))%p).ravel())
   rows.append(np.array(comm).T)
   jet.J.cache_clear();jet.L.cache_clear();jet.bracket.cache_clear()
  if not rows:continue
  R,piv=rref(np.concatenate(rows,axis=0),p);rows=[R[:len(piv)]]
  print('n',n,'rank',len(piv),'null',len(terms)-len(piv),flush=True)
 V=null(rows[0],p)
 for i in range(V.shape[1]):print([(t,int(c)) for t,c in zip(terms,V[:,i]) if c],flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
