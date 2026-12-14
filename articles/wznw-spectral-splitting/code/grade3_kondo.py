"""Symbolic Kondo-assisted splitting and all real collision points at grade 3.
All computations use exact rational functions or number fields.
"""
import sympy as S
from perturb import Jets
from kondo import kblock
x,a,z=S.symbols('x a z')
jet=Jets(a,3);bs,A=jet.block(3,3);K=kblock(jet,3,3,bs)
A0,A1,A2,A3=[M.applyfunc(S.expand) for M in A]
B0,B1,B2=[M.applyfunc(S.expand) for M in K[1:]]
assert K[0]==S.zeros(6)
assert (A0*B0-B0*A0).applyfunc(S.expand)==S.zeros(6)
Gm=S.diag(2,2,48,8,2,6)
assert (Gm*A0-A0.T*Gm).applyfunc(S.expand)==S.zeros(6)
assert (Gm*B0-B0.T*Gm).applyfunc(S.expand)==S.zeros(6)
F=9*a**4-60*a**2-80;G=3*(3*a*a+8)*(9*a**4+48*a*a+496);H=9*a**4+156*a*a+496
V=S.Matrix.hstack(S.Matrix([0,-1,0,0,1,0]),S.Matrix([36*a*a+96,-3*a*(3*a*a-4),24,-36*a,-3*a*(3*a*a-4),12*a*a-16]))
W=((V.T*Gm*V).inv()*V.T*Gm).applyfunc(S.factor)
assert (A0*V-6*V).applyfunc(S.expand)==S.zeros(6,2)
assert (B0*V-(3*a*a-4)*V/8).applyfunc(S.expand)==S.zeros(6,2)
AA=(W*A1*V).applyfunc(S.factor);BB=(W*B1*V).applyfunc(S.factor)
assert (AA-S.Matrix([[0,2*F],[2*F/G,0]])).applyfunc(S.cancel)==S.zeros(2)
assert (BB-S.Matrix([[0,-H/4],[-H/(4*G),0]])).applyfunc(S.cancel)==S.zeros(2)
print('generic doublet: local slopes squared =',S.factor(AA.det()*-1))
print('generic doublet: normalized Kondo slopes squared =',S.factor(BB.det()*-1))
print('ratio =',S.factor(AA[0,1]/BB[0,1]))
Q=x**3-(65+7*z)*x*x+(1088+118*z+15*z*z)*x-1924-712*z-93*z*z-9*z**3
assert S.expand(A0.charpoly(x).as_expr()-(x-6)**2*(x-14-3*a*a)*Q.subs(z,a*a))==0
print('Q discriminant:',S.factor(S.discriminant(Q,x)))
print('Q at 6:',S.factor(Q.subs(x,6)))
print('Q at 14+3z:',S.factor(Q.subs(x,14+3*z)))

# Exact linear algebra in Q[a]/(f), with inversion by extended Euclidean algorithm.
class Field:
 def __init__(self,f):self.f=S.Poly(f,a,domain=S.QQ);assert self.f.is_irreducible
 def red(self,e):
  n,d=S.fraction(S.cancel(e));return S.rem(S.Poly(n,a,domain=S.QQ)*S.invert(S.Poly(d,a,domain=S.QQ),self.f),self.f).as_expr()
 def mat(self,M):return M.applyfunc(self.red)
 def rref(self,M):
  R=self.mat(M);piv=[];i=0
  for k in range(R.cols):
   j=next((j for j in range(i,R.rows) if R[j,k]!=0),None)
   if j is None:continue
   R.row_swap(i,j);R[i,:]=self.mat(R[i,:]*self.red(1/R[i,k]))
   for j in range(R.rows):
    if j!=i and R[j,k]!=0:R[j,:]=self.mat(R[j,:]-R[j,k]*R[i,:])
   piv.append(k);i+=1
   if i==R.rows:break
  return R,piv
 def inv(self,M):
  R,piv=self.rref(M.row_join(S.eye(M.rows)));assert piv==list(range(M.rows));return R[:,M.rows:]
 def null(self,M):
  R,piv=self.rref(M);free=[k for k in range(M.cols) if k not in piv];V=S.zeros(M.cols,len(free))
  for j,k in enumerate(free):
   V[k,j]=1
   for i,l in enumerate(piv):V[l,j]=-R[i,k]
  assert self.mat(M*V)==S.zeros(M.rows,len(free));return V
 def char(self,M):
  return S.Poly.from_list([self.red(c) for c in M.charpoly(x).all_coeffs()],x).as_expr()

def collision(label,f,lam,expect_dim):
 k=Field(f);red=k.red;mat=k.mat;I=S.eye(6);M=mat(A0);N=mat(A1);O=mat(A2);L=red(lam)
 V=k.null(M-L*I);assert V.cols==expect_dim
 W=mat(k.inv(mat(V.T*Gm*V))*V.T*Gm);P=mat(V*W);Q=I-P
 U=mat(W*N*V);C=mat(W*mat(B0)*V)
 print(label,'lambda',L,'dim',V.cols,'local first char',S.factor(k.char(U)),'Kondo limit char',S.factor(k.char(C)))
 if expect_dim==3:
  assert S.expand(k.char(U)-x*(x*x-S.Rational(100,69)))==0
  return
 assert U==S.zeros(2)
 R=mat(Q*k.inv(mat(L*I-M+P))*Q)
 M2=mat(W*mat(O+N*R*N)*V)
 disc=red(M2.trace()**2-4*M2.det())
 print('  local second discriminant =',disc)
 assert disc!=0

collision('triple',a*a-5,6,3)
collision('two cubic roots',3*a*a-77,37,2)
collision('linear-cubic crossing',9*a**4+24*a*a-92,14+3*a*a,2)
print('All additional real collision points certified.')
