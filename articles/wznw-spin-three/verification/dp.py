from fourth import *
from functools import cache
import sympy as s
H,Z=s.symbols('H z')
@cache
def words(d,q,l=1):
 if d==0:return ((),) if q==0 else ()
 if abs(q)*l>d:return ()
 return tuple(((-l,)*a+(l,)*b+v) for a in range(d//l+1) for b in range(d//l-a+1) for v in words(d-(a+b)*l,q+a-b,l+1)) if l<=d else ()
@cache
def ws(d,q):return tuple(tuple(sorted(w)) for w in words(d,q))
def dmat(d,q,h=H):
 W=ws(d,q);index={w:i for i,w in enumerate(W)}
 M=s.zeros(len(W))
 for i,w in enumerate(W):
  for a,v,r,f in down(w):
   for z,y in up(v,a):
    M[index[z],i]-=2*r*y
  M[i,i]+=-h*P(w,2)+(d-P(w,3))//3-d*d
 return M
def test(d,q):
 W=ws(d,q); D=dmat(d,q)
 E=s.Poly(D.charpoly(Z).as_expr(),Z)
 print(d,q,len(W),'slopes/intercepts',[(P(w,2),D[i,i].subs(H,0) if hasattr(D[i,i],'subs') else int(D[i,i])) for i,w in enumerate(W)])
 print('factors',[(s.degree(f,Z),m) for f,m in s.factor_list(E.as_expr())[1]])
 for h in range(min(d+1,7)):
  p=s.factor(E.as_expr().subs(H,h))
  print(h,p)
if __name__=='__main__':
 for d in range(2,8):
  test(d,0)
  if d<6:test(d,1)

