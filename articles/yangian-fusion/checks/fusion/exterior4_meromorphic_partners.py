#!/usr/bin/env python3
"""Full spectral self-reflection on the Λ²C4 spectator blocks."""
from pathlib import Path
import json,sympy as sp
from fusion_exact import assert_zero,perm_matrix


def setup():
 labels=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
 B=sp.zeros(6);B[0,5]=B[5,0]=1;B[1,4]=B[4,1]=-1;B[2,3]=B[3,2]=1
 om=sp.Matrix([B[i,j] for i in range(6) for j in range(6)]);C=om*om.T
 P=perm_matrix(6,2,0,1);I=sp.eye(36)
 def R(s):return (s+2)*(s*I+P)-s*C
 def T(M):
  t=sp.zeros(6)
  for i in range(2):
   for j in range(2):t[i+1,j+3]=M[i,j]
  return t
 return R,T


def main():
 u,v=sp.symbols('u v');m,p,q,r,n,P,Q,Rr=sp.symbols('m p q r n P Q R')
 M=sp.Matrix([[m+p,q],[r,m-p]]);N=sp.Matrix([[n+P,Q],[Rr,n-P]])
 R,T=setup();X=sp.kronecker_product(T(M),sp.eye(6));Y=sp.kronecker_product(sp.eye(6),T(N))
 raw=R(u-v)*X*R(u+v)*Y-Y*R(u+v)*X*R(u-v)
 factor=(u+v)*(u-v+2)
 red=sp.SparseMatrix(raw.applyfunc(lambda x:sp.cancel(x/factor)))
 # All nonzero support is Wb⊗Wb -> Wa⊗Wa, giving a4×4 exact equation.
 out=[6*i+j for i in [1,2] for j in [1,2]];inp=[6*i+j for i in [3,4] for j in [3,4]]
 for i,j in red.todok():assert i in out and j in inp
 E=red[out,inp]
 print('REDUCED4x4 MATRIX')
 for i in range(4):print([sp.factor(x) for x in E.row(i)],flush=True)
 # Hypothesis: traceless parts are collinear and one scalar vector identity.
 comm=[p*Q-P*q,p*Rr-P*r,q*Rr-Q*r]
 # Derive diagonal subfamily first.
 diag=E.subs({q:0,r:0,Q:0,Rr:0})
 print('DIAGONAL M,N RESIDUAL',[[str(sp.factor(x)) for x in diag.row(i)] for i in range(4)],flush=True)
 # Exact equality with a smaller ordinary reflection equation at shifted sum.
 flip=perm_matrix(2,2,0,1);I4=sp.eye(4)
 rm=(u-v)*I4+flip;rp=(u+v+1)*I4+flip
 m1=sp.kronecker_product(M,sp.eye(2));m2=sp.kronecker_product(sp.eye(2),N)
 standard=rm*m1*rp*m2-m2*rp*m1*rm
 assert_zero(E-standard,'exact shifted ordinary2x2 reflection residual')
 k1=p*Q-P*q;k2=p*Rr-P*r;k3=q*Rr-Q*r
 bp=(2*u+1)*m*P-(2*v+1)*n*p
 bq=(2*u+1)*m*Q-(2*v+1)*n*q
 br=(2*u+1)*m*Rr-(2*v+1)*n*r
 reconstructed=sp.Matrix([
 [(u-v+1)*k3,(2*u+3)*k1+bq,-(2*v+1)*k1-bq,0],
 [-(2*u+3)*k2-br,-(u+v+2)*k3,2*bp,-(2*v+1)*k1+bq],
 [(2*v+1)*k2+br,-2*bp,(u+v+2)*k3,(2*u+3)*k1-bq],
 [0,(2*v+1)*k2-br,-(2*u+3)*k2+br,-(u-v+1)*k3]])
 assert_zero(E-reconstructed,'six scalar constraints reconstruct all16 residual entries')
 xi,hp,hq,hr=sp.symbols('xi hp hq hr')
 fam={m:xi,n:xi,p:(2*u+1)*hp,q:(2*u+1)*hq,r:(2*u+1)*hr,P:(2*v+1)*hp,Q:(2*v+1)*hq,Rr:(2*v+1)*hr}
 assert_zero(E.subs(fam),'full meromorphic-family generator xiI+(2u+1)H')
 data={'variables':{'M':'[[m+p,q],[r,m-p]]','N':'[[n+P,Q],[R,n-P]]'},'common_scalar':'(u+v)(u-v+2)','reduced_residual':[[str(sp.factor(x)) for x in E.row(i)] for i in range(4)],'constraints':[str(z) for z in [k1,k2,k3,bp,bq,br]],'classification':'M(u)=f(u)[xi I+(2u+1)H], H fixed traceless2x2','exact_shifted_RE_identity':True}
 Path(__file__).with_name('exterior4_meromorphic_constraints.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':main()
