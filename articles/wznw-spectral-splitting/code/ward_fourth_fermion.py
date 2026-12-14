"""Normal-symbol Ward recursion at weight four. Exact finite-field arithmetic."""
from functools import lru_cache
from itertools import combinations_with_replacement
from collections import defaultdict
from math import factorial
from fractions import Fraction as F
import sympy as S
P=1000033

def mod(x,p=P):
 x=F(x);return x.numerator*pow(x.denominator,-1,p)%p

class WardSymbol:
 def __init__(self,c=3,prime=P):
  self.p=prime;self.c=mod(c,prime); self.beta2=mod((1-F(c))/12,prime)
  self.beta=int(S.sqrt_mod(self.beta2,prime));self.inv={}
  self.a=-2*(self.c+2)*pow(3*(5*self.c+22)%prime,-1,prime)%prime
  self.b=8*pow((5*self.c+22)%prime,-1,prime)%prime
 def invn(self,x):
  if x not in self.inv:self.inv[x]=pow(x%self.p,-1,self.p)
  return self.inv[x]
 def z(self,s,I):return self._z(s,tuple(sorted(I)))
 @lru_cache(None)
 def _z(self,s,I):
  l=len(I);p=self.p
  if l==0:return int(s==0)
  if l>s or s==0:return 0
  i,*J=I;m=-i;r=sum(I);sgn=1 if m>0 else -1
  value=(3*m-r)*self._z(s-1,tuple(J))-self.beta*m*m*self._z(s-1,I)
  for j,k in enumerate(J):
   a=k-m
   if a:value+=a*self.z(s-1,J[:j]+J[j+1:]+[a])
  # Double contractions (the symmetric kernel uses factorial normalization).
  if l+1<=s-1:
   value-=sgn*sum(a*(abs(m)-a)*self.z(s-1,J+[-sgn*a,-sgn*(abs(m)-a)]) for a in range(1,abs(m)))*self.invn(2)
  return value*self.invn(m)%p
 def R(self,s,I):
  # coefficient of p_momentum^{-s}, s>0. No Virasoro pole for s>0.
  p=self.p;b2=self.beta2
  return (-self.b*self.invn(4)*self.z(s+4,I)-(self.a-self.b*b2)*self.invn(2)*self.z(s+2,I)-(-self.a*b2*self.invn(2)+self.b*b2*b2*self.invn(4))*self.z(s,I))%p

def rat(x,p=P):
 from sympy.polys.modulargcd import _integer_rational_reconstruction
 from sympy.polys.domains import ZZ
 return _integer_rational_reconstruction(ZZ(int(x)%p),ZZ(p),ZZ)

if __name__=='__main__':
 w=WardSymbol();print('beta',w.beta,w.beta2)
 for I in [(-1,1),(-2,2),(-3,3),(-4,4),(-1,-1,2),(-2,1,1),(-1,-2,3),(-3,1,2),(-2,-3,5),(-5,2,3),(-1,-1,1,1),(-2,-1,1,2),(-2,-2,1,3),(-1,-1,-1,3),(-1,-1,-1,1,2),(-1,-2,-3,1,2,3),(-1,-1,-1,-1,1,1,2)]:
  print(I, 'z4',rat(w.z(4,I)), 'R1',rat(w.R(1,I)),'R2',rat(w.R(2,I)), 'R2/beta',rat(w.R(2,I)*w.invn(w.beta)), 'R3',rat(w.R(3,I)), 'R3/beta',rat(w.R(3,I)*w.invn(w.beta)))
