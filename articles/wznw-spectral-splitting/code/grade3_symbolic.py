"""Exact a-dependent n=3,q=0 doublet; special real momentum at which first jet vanishes."""
import sympy as S
from perturb import Jets
from sympy.polys.matrices import DomainMatrix
x,a,alpha=S.symbols('x a alpha'); f=S.Poly(9*a**4-60*a**2-80,a)
bs,mat=Jets(a,3).block(3,3);A,B,C,D3=[M.applyfunc(S.expand) for M in mat]
G=S.diag(2,2,48,8,2,6)
V=S.Matrix.hstack(S.Matrix([0,-1,0,0,1,0]),S.Matrix([4*(9*a*a+24),-3*a*(3*a*a-4),24,-36*a,-3*a*(3*a*a-4),4*(3*a*a-4)]))
assert A*V==6*V or (A*V-6*V).applyfunc(S.expand)==S.zeros(6,2)
assert (G*A-A.T*G).applyfunc(S.expand)==S.zeros(6)
W=(V.T*G*V).inv()*V.T*G; W=W.applyfunc(S.factor)
P=(V*W).applyfunc(S.factor);Q=S.eye(6)-P
K=(W*B*V).applyfunc(S.factor)
print('basis',bs);print('V=',V); print('K1=',K);print('K1char=',S.factor(K.charpoly(x).as_expr()))
D=S.diag(*[S.Rational(2,3)*sum(r**3 for r,t in w) for w in bs]);Aalpha=A+(alpha-1)*D
Ve=S.eye(6)[:,[0,1,2,3,5]];Ve[4,1]=1;Ae=(Aalpha*Ve)[[0,1,2,3,5],:]
print('parity+ evaluation at odd eigenvalue for general alpha:',S.factor((6*alpha*S.eye(5)-Ae).det()))
print('char A0',S.factor(A.charpoly(x).as_expr()))
# Work in Q[a]/f, with all rational-function denominators checked invertible.
def red(e):
 num,den=S.fraction(S.cancel(e));g=S.Poly(num,a,domain=S.QQ);h=S.Poly(den,a,domain=S.QQ);return S.rem(g*S.invert(h,f),f).as_expr()
def mr(M):return M.applyfunc(red)
assert mr(K)==S.zeros(2)
# inverse of 6I-A+P on the complement: compute using polynomial ring field operations
# via exact elimination in Q[a]/f.
def invmod(M):
 d=M.rows;R=mr(M.row_join(S.eye(d)))
 for i in range(d):
  j=next(j for j in range(i,d) if R[j,i]!=0);R.row_swap(i,j);R[i,:]=mr(R[i,:]*red(1/R[i,i]));
  for j in range(d):
   if j!=i and R[j,i]!=0:R[j,:]=mr(R[j,:]-R[j,i]*R[i,:])
 assert R[:,:d]==S.eye(d);return R[:,d:]
Pr=mr(P);Qr=mr(Q);Ar=mr(A);Br=mr(B);Cr=mr(C);Wr=mr(W);Vr=mr(V)
res=mr(Qr*invmod(6*S.eye(6)-Ar+Pr)*Qr)
K2=mr(Wr*mr(Cr+mr(Br*res*Br))*Vr)
print('K2 at 9a^4-60a^2-80=0:',K2)
print('K2 discriminant:',red(K2.trace()**2-4*K2.det()))
assert K2==K2[0,0]*S.eye(2)
D3r=mr(D3)
K3=mr(Wr*mr(D3r+mr(Cr*res*Br)+mr(Br*res*Cr)+mr(Br*res*Br*res*Br))*Vr)
print('K3 at special momentum:',K3)
print('K3 discriminant:',red(K3.trace()**2-4*K3.det()))
assert red(K3.trace()**2-4*K3.det())!=0
