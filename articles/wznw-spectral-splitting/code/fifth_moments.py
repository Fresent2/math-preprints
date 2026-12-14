"""Exact fourth-order (scaled inverse FF momentum) neutral normal form.
Uses sparse exterior states and the universal Ward normal symbols through p^{-3}.
Compute finite-field certificates or rational values (prime=0).
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
from neutral_schur import partitions,content,hooks,kappa,tau,move,J
from neutral_quartic import J5
from quartic_certificate import signed_replace,positions
import sympy as S
import sys

class Neutral:
 def __init__(self,n,prime=1000033,kind='wznw'):
  self.n=n;self.L=n+2;self.p=prime;self.kind=kind
  self.alpha=self.rat(1,2) if kind=='wznw' else self.rat(1)
 def rat(self,a,b=1):return (a*pow(b%self.p,-1,self.p)%self.p) if self.p else F(a,b)
 def mod(self,a):return a%self.p if self.p else a
 @lru_cache(None)
 def bits(self,part):return sum(1<<((part[i] if i<len(part) else 0)-i-1+self.L) for i in range(self.L))
 @lru_cache(None)
 def part(self,w):return tuple(a for i,x in enumerate(reversed(list(positions(w)))) if (a:=x-(self.L-1-i))>0)
 @lru_cache(None)
 def moments(self,w):
  vals=content(self.part(w));return (self.n,2*sum(vals),sum(c*c for c in vals),sum(c**3 for c in vals),sum(c**4 for c in vals),sum(c**5 for c in vals))
 @lru_cache(None)
 def kap(self,w):
  return sum((i-self.L)*(i-self.L+1) for i in positions(w))-sum(i*(i+1) for i in range(-self.L,0))
 @lru_cache(None)
 def jdiag(self,w):
  return self.n**2+self.moments(w)[2]
 @lru_cache(None)
 def adiag(self,w):
  val=self.jdiag(w)*self.alpha
  if self.kind=='wznw':val+=self.moments(w)[2]+self.rat(self.n,12)
  return self.mod(val)
 def bdiag(self,w):
  n,k,T,U,*_=self.moments(w)
  mu=self.rat(5,8)*U+self.rat(6*n+1,16)*k
  return self.mod(self.alpha*self.alpha*mu)
 @lru_cache(None)
 def neigh(self,w):
  occ=list(positions(w));lo=next(i for i in range(2*self.L+1) if not ((w>>i)&1));hi=max(occ);out=[]
  # Two occupied positions scatter into two vacant positions preserving momentum.
  active=[x for x in occ if x+hi>=2*lo+1]
  for b,a in combinations(active,2):
   s=a+b
   if s<=2*lo:continue
   for d in range(lo,(s-1)//2+1):
    c=s-d
    if (w>>d)&1 or (w>>c)&1:continue
    v,amp=signed_replace(w,a,b,c,d)
    den=a*a+b*b-c*c-d*d
    assert den
    out.append((v,amp,den,(a-c)**2+(a-d)**2,s-2*self.L+1))
  return tuple(out)
 def pair(self,w,v):
  # Returns J, J5, C4 on a single edge. The diagonal of C4 is a weighted hook sum.
  if v==w:
   H4=0;C4=0
   for a in positions(w):
    for b in range(a):
     if (w>>b)&1:continue
     H4+=(a-b)**4; C4+=2*(a-b)**4*(a+b-2*self.L+1)
   return self.jdiag(w),H4,C4
  if (w^v).bit_count()!=4:return 0,0,0
  b,a=list(positions(w&~v));d,c=list(positions(v&~w))
  if a+b!=c+d:return 0,0,0
  vw,amp=signed_replace(w,a,b,c,d);assert vw==v
  j5=amp*((a-c)**2+(a-d)**2)
  return amp,j5,2*(a+b-2*self.L+1)*j5
 def c_entry(self,w,v):
  if self.kind!='wznw':return 0
  _,j5,_=self.pair(w,v);return self.rat(-1,45)*(j5-(self.n if w==v else 0))
 def d_entry(self,w,v):
  if self.kind!='wznw':return 0
  _,_,c4=self.pair(w,v);return self.rat(1,90)*c4+(self.rat(1,45)*self.kap(w) if w==v else 0)
 @lru_cache(None)
 def vec(self,w):
  return {v:self.mod(self.alpha*self.rat(amp,den)) for v,amp,den,_,_ in self.neigh(w)}
 def dot(self,a,b):
  if len(a)>len(b):a,b=b,a
  return self.mod(sum(x*b.get(i,0) for i,x in a.items()))
 def tvec(self,w):
  v=self.vec(w);a=self.adiag(w);out=defaultdict(int)
  for y,x in v.items():
   out[y]+=x*(self.adiag(y)-a)
   for z,amp,*_ in self.neigh(y):out[z]+=x*self.alpha*amp
  return {z:self.mod(x) for z,x in out.items() if self.mod(x)}
 def b3(self,w,v,tw):
  assert self.moments(w)[:3]==self.moments(v)[:3]
  return self.mod(self.c_entry(w,v)+self.dot(self.vec(v),tw))
 def b4(self,w,v,tw,tv):
  assert self.moments(w)[:4]==self.moments(v)[:4]
  k=self.kap(w);vw=self.vec(w);vv=self.vec(v)
  # D, the two A-C cross terms, and the corrected fourth-order denominator.
  x=self.d_entry(w,v)+sum(a*self.c_entry(z,v) for z,a in vw.items())+sum(a*self.c_entry(z,w) for z,a in vv.items())
  if len(tw)>len(tv):tw,tv=tv,tw
  x+=sum(self.rat(1,k-self.kap(z))*a*tv[z] for z,a in tw.items() if z in tv and self.kap(z)!=k)
  x-=self.bdiag(w)*self.dot(vw,vv)
  return self.mod(x)
 def corrected(self,ps,group):
  """Residual block with common first five moments; group shares kappa,tau.
  B2 is diagonal from the cubic theorem; B3 restricted to common B2 labels
  is diagonal (quartic theorem), but transitions to different B2 labels
  MUST be included in fourth-order nested Schur complement.
  """
  ws=[self.bits(p) for p in ps];gs=[self.bits(p) for p in group];ts=[self.tvec(w) for w in ws];bs=[]
  for w,t in zip(ws,ts):
   # independently check B2 diagonal and its known eigenvalue for these rows
   assert self.mod(sum(a*self.alpha*amp for v,amp,*_ in self.neigh(w) for a in [self.vec(w).get(v,0)]))==self.bdiag(w)
   b={v:self.b3(w,v,t) for v in gs};bs.append(b)
   for v in gs:
    if v!=w and self.moments(v)[:4]==self.moments(w)[:4]:assert b[v]==0,('quartic offdiag',self.part(v),self.part(w),b[v])
  K=[];nonzero=[]
  for i,w in enumerate(ws):
   row=[]
   for j,v in enumerate(ws):
    val=self.b4(w,v,ts[i],ts[j]);extra=0
    for z in gs:
     if self.moments(z)[:4]==self.moments(w)[:4]:continue
     # For all distinct cubic contents b_i-b_z is nonzero rational; verify mod.
     term=self.mod(bs[i][z]*bs[j][z]);
     if term:
      delta=self.mod(self.bdiag(w)-self.bdiag(z));assert delta
      extra+=term*self.rat(1,int(delta)) if self.p else term/delta
    row.append(self.mod(val+extra));
    if self.mod(extra):nonzero.append((i,j,self.mod(extra)))
   K.append(row)
  assert K==list(map(list,zip(*K)))
  return K,nonzero,bs
 def clear(self):
  for fn in (self.bits,self.part,self.moments,self.kap,self.jdiag,self.adiag,self.neigh,self.vec):fn.cache_clear()

def grade42(prime=1000033,kind='wznw'):
 from collections import defaultdict
 n=42;calc=Neutral(n,prime,kind);groups=defaultdict(list);labels=defaultdict(list)
 for p in partitions(n):
  c=content(p);x=(2*sum(c),sum(t*t for t in c));groups[x].append(p);labels[x+(sum(t**3 for t in c),sum(t**4 for t in c))].append(p)
 for lab,ps in labels.items():
  if len(ps)>1:
   K,extra,bs=calc.corrected(ps,groups[lab[:2]]);print('target',lab,ps,'group',len(groups[lab[:2]]),'matrix',K,'nested extras',extra,flush=True)
   print('third couplings to different cubic labels',[(i,calc.part(v),b) for i,row in enumerate(bs) for v,b in row.items() if v!=calc.bits(ps[i]) and b],flush=True)
   if len(ps)==2:
    disc=calc.mod((K[0][0]-K[1][1])**2+4*K[0][1]*K[1][0]);print('disc',disc,'difference',calc.mod(K[0][0]-K[1][1]),'p5',calc.moments(calc.bits(ps[0]))[-1]-calc.moments(calc.bits(ps[1]))[-1],flush=True);assert disc
 calc.clear()

def compare_edges(N=8):
 for n in range(N+1):
  c=Neutral(n,0);ct=0
  for p in partitions(n):
   w=c.bits(p); assert c.kap(w)==kappa(p)
   js=J(p);j5=J5(p)
   for v,a in js.items():
    v=c.bits(v);j,jj5,c4=c.pair(w,v)
    assert j==a and jj5==j5.get(c.part(v),0),(p,c.part(v),j,a,jj5,j5.get(c.part(v),0))
   # independent weighted hook formula from Schur b_r transitions
   C4=2*sum(r**3*(kappa(p)-kappa(v))*a*a for r in range(1,n+1) for v,a in move(p,-r).items())
   assert c.pair(w,w)[2]==C4
   ct+=1
  c.clear();print('checked exterior J,J5, C4 grade',n,ct,flush=True)

if __name__=='__main__':
 if sys.argv[1]=='cross':compare_edges(int(sys.argv[2]))
 elif sys.argv[1]=='42':grade42(int(sys.argv[2]) if len(sys.argv)>2 else 1000033,sys.argv[3] if len(sys.argv)>3 else 'wznw')
