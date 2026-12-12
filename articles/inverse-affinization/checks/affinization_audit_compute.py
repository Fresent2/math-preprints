import sympy as s
q,u,v,a,c=s.symbols('q u v a c', nonzero=True)
w=q-1/q

def Tmat(n):
 T=s.zeros(n*n)
 for i in range(n):
  for j in range(n):
   if i==j: T[i*n+j,i*n+j]=q
   else:
    T[j*n+i,i*n+j]=1
    if i>j:T[i*n+j,i*n+j]=w
 return T

def residual(K):
 n=K.rows;T=Tmat(n);I=s.eye(n*n)
 B=lambda z:(1-z)*T+w*z*I
 M=s.kronecker_product(s.eye(n),K)
 Mv=M.subs(u,v)
 R=B(u/v)*M*B(u*v)*Mv-Mv*B(u*v)*M*B(u/v)
 return [(i,j,s.factor(R[i,j])) for i in range(n*n) for j in range(n*n) if s.factor(R[i,j])!=0]
if __name__=='__main__':
 f=(a-1/u)/(a-u);h=u-1/u
 for E in [(0,1),(1,0),(0,2),(2,0)]:
  K=s.diag(1,1,f);K[E]=h if E[0]<2 and E[1]<2 else h/(a-u)
  R=residual(K)
  print('arrow',E,'residual count',len(R), 'first',R[:3])
