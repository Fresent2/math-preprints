"""Symbolic normal-symbol Ward recursion, no interpolation in modes.
Z_{s,l} is the symmetric factorial kernel in the p^{-s} coefficient of z_r.
The sign branches of the Wick double contraction are proved equal as polynomials.
"""
import sympy as S
from functools import lru_cache
from collections import defaultdict
b=S.Symbol('beta');xs=S.symbols('x0:8');a=S.Symbol('a',integer=True)

def replace(f,args):return f.xreplace(dict(zip(xs,args)))

@lru_cache(None)
def Z(s,l):
 if l==0:return S.Integer(s==0)
 if l>s or s<=0:return S.Integer(0)
 m=-xs[0];J=list(xs[1:l]);r=sum(xs[:l]);
 v=(3*m-r)*replace(Z(s-1,l-1),J)-b*m*m*Z(s-1,l)
 for j,k in enumerate(J):
  v+=(k-m)*replace(Z(s-1,l-1),J[:j]+J[j+1:]+[k-m])
 # For m positive, indices in the double contraction are -a, a-m.
 # For m negative, reverse their signs and sum through -m-1.
 if (z:=Z(s-1,l+1))!=0:
  P=S.Poly(S.expand(a*(m-a)*replace(z,J+[-a,a-m])),a)
  plus=sum(c*S.summation(a**k[0],(a,1,m-1)) for k,c in P.terms())
  P=S.Poly(S.expand(a*(-m-a)*replace(z,J+[a,-m-a])),a)
  minus=-sum(c*S.summation(a**k[0],(a,1,-m-1)) for k,c in P.terms())
  assert S.expand(plus-minus)==0,('sign branch',s,l,S.factor(plus-minus))
  v-=plus/2
 w=S.cancel(v/m)
 assert S.denom(w)==1 or not S.denom(w).free_symbols,('pole',s,l,w)
 w=S.expand(w)
 for i in range(1,l):assert S.expand(w-w.xreplace({xs[0]:xs[i],xs[i]:xs[0]}))==0,('not symmetric',s,l)
 return w

def specialize(expr,l):return S.expand(expr.subs(xs[l-1],-sum(xs[:l-1])))

def r_coeff(s,l):
 c=1-12*b*b;A=-2*(c+2)/(3*(5*c+22));B=8/(5*c+22)
 R=-B/4*Z(s+4,l)-(A/2-B*b*b/2)*Z(s+2,l)-(-A*b*b/2+B*b**4/4)*Z(s,l)
 return S.factor(specialize(R,l))

if __name__=='__main__':
 for s in range(1,8):
  for l in range(1,s+1):
   z=Z(s,l);print('Z',s,l,'terms',len(S.Add.make_args(z)),flush=True)
 print('Ward negative-power coefficients')
 for s in (1,2,3):
  for l in range(2,s+5):
   R=r_coeff(s,l); print('R',s,l,R,flush=True)
   R3=S.cancel(R.subs(b*b,-S.Rational(1,6)))
   # beta^2=-1/6 but powers of beta odd may need reduction
   num,den=S.fraction(R);num=S.rem(num,b*b+S.Rational(1,6),b);den=S.rem(den,b*b+S.Rational(1,6),b)
   R3=S.factor(num/den)
   print(' c=3',R3,flush=True)
   I=xs[:l-1]+(-sum(xs[:l-1]),);expected=0
   if (s,l)==(2,2):expected=2*b*b*(I[0]**4-1)/5
   if (s,l)==(2,3):expected=2*b*S.prod(I)
   if (s,l)==(3,3):expected=-2*b*b*(sum(i**4 for i in I)+2)/5
   if (s,l)==(3,4):expected=-4*b*sum(i**3 for i in I)/3
   assert S.cancel(R-expected)==0,(s,l)
 print('All stated Ward normal-symbol coefficients verified exactly.')
