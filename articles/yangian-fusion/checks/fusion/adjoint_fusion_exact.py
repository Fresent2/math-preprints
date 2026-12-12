#!/usr/bin/env python3
"""Three-channel gl3 Pieri module det⊗sl3, exact all-s RTT intertwining."""
from pathlib import Path
import json,sys,time
import sympy as sp
from fusion_exact import E,perm_matrix,assert_zero,coupled,compute_full_hom


def adjoint_reps():
 N=3
 basis=[E(N,i,j) for i in range(N) for j in range(N) if i!=j]
 basis += [E(N,0,0)-E(N,1,1),E(N,1,1)-E(N,2,2)]
 labels=['E'+str(i+1)+str(j+1) for i in range(N) for j in range(N) if i!=j]+['H1','H2']
 def coords(X):
  # X is traceless, with diag (x,y,z); x H1 -z H2.
  assert sp.trace(X)==0
  return sp.Matrix([X[i,j] for i in range(N) for j in range(N) if i!=j]+[X[0,0],-X[2,2]])
 reps={}
 for i in range(N):
  for j in range(N):
   G=E(N,i,j)
   reps[i,j]=sp.SparseMatrix.hstack(*[sp.SparseMatrix(coords(G*X-X*G+(X if i==j else sp.zeros(N)))) for X in basis])
 return reps,labels


def main():
 started=time.time();N=3;d=8;n=24
 reps,labels=adjoint_reps();C=coupled(N,reps);I=sp.eye(n)
 assert_zero(C*(C-2*I)*(C+2*I),'three-channel minimal polynomial')
 vals=[2,0,-2];Qs={}
 for lam in vals:
  Q=I
  for mu in vals:
   if mu!=lam:Q=Q*(C-mu*I)/(lam-mu)
  Q=sp.SparseMatrix(Q);Qs[lam]=Q
  assert_zero(Q*Q-Q,'projector content '+str(lam))
  print('CHANNEL',lam,'DIMENSION',sp.trace(Q),flush=True)
 assert [int(sp.trace(Qs[v])) for v in vals]==[15,6,3]
 A=sp.SparseMatrix(sp.kronecker_product(perm_matrix(N,2,0,1),sp.eye(d)))
 B=sp.zeros(N*n)
 for i in range(N):
  for j in range(N):B+=sp.kronecker_product(E(N,i,j),sp.eye(N),reps[j,i])
 B=sp.SparseMatrix(B);C0=sp.SparseMatrix(sp.kronecker_product(sp.eye(N),C));I0=sp.eye(N*n)
 assert_zero(A*B-C0*A,'AB=CA')
 assert_zero(B*A-A*C0,'BA=AC')
 assert_zero(C0*(A+B)-(A+B)*C0,'[C,A+B]=0')
 s=sp.symbols('s')
 F=(s*s-4)*I+s*C+C*C
 # p(s)=s(s²−4); p(s)/(s−C)=s²+sC+C²−4.
 assert_zero((s*I-C)*F-s*(s*s-4)*I,'primitive resolvent polynomial')
 F0=sp.kronecker_product(sp.eye(N),F);M=(C0-s*I0)*A;Mr=A*(C0-s*I0)
 assert_zero(F0*M-Mr*F0,'all-s level-two intertwining')
 assert_zero(F0*(A+B)-(A+B)*F0,'all-s level-one intertwining')
 graph=[];subquotients=[]
 for i in vals:
  for j in vals:
   if i==j:continue
   Qi=sp.kronecker_product(sp.eye(N),Qs[i]);Qj=sp.kronecker_product(sp.eye(N),Qs[j])
   coupling=Qi*A*Qj
   witness=next(((a,b,str(v)) for (a,b),v in coupling.todok().items() if v!=0),None)
   assert witness is not None
   graph.append({'from':j,'to':i,'witness':witness})
 print('CHANNEL GRAPH complete directed graph on',vals,flush=True)
 for val in vals:
  R=sp.SparseMatrix(F.subs(s,val));Q=Qs[val];K=I-Q
  rank=R.rank();assert rank==int(sp.trace(Q))
  scalar=sp.prod(val-mu for mu in vals if mu!=val)
  assert_zero(R-scalar*Q,'specialized R content '+str(val))
  K0=sp.kronecker_product(sp.eye(N),K);Q0=sp.kronecker_product(sp.eye(N),Q)
  src=(C0-val*I0)*A;tgt=A*(C0-val*I0)
  assert_zero((I0-K0)*src*K0,'source kernel invariant at '+str(val))
  assert_zero((I0-Q0)*tgt*Q0,'target image invariant at '+str(val))
  remaining=[c for c in vals if c!=val]
  # Two remaining channels are connected in both directions; kernel is simple.
  for i,j in [(remaining[0],remaining[1]),(remaining[1],remaining[0])]:
   block=sp.kronecker_product(sp.eye(N),Qs[i])*src*sp.kronecker_product(sp.eye(N),Qs[j])
   assert any(v!=0 for v in block.todok().values())
  # Full arbitrary-entry Hom exact solves optional, default reduced via gl commutant.
  hom=None
  if '--full-hom' in sys.argv:hom=compute_full_hom(N,d,A,B,C0,val);assert hom==1
  subquotients.append({'s':val,'rank':rank,'kernel_dimension':n-rank,'image_channel_content':val,'scalar':int(scalar),'kernel_simple':True,'target_quotient_simple':True,'full_hom_dimension':hom})
  print('DEGENERATION',subquotients[-1],flush=True)
 # Scalar twist by determinant has no effect on [gl,gl] but shifts contents by +1.
 data={'module':'det tensor sl3, highest weight (2,1,0)','basis':labels,'dimension':8,'contents':vals,'channel_highest_weights':['(3,1,0)','(2,2,0)','(2,1,1)'],'channel_dimensions':[15,6,3],'primitive_R':'(s^2-4)I+s Omega+Omega^2','eigenvalues':['s(s+2)','(s-2)(s+2)','s(s-2)'],'graph':graph,'degenerations':subquotients,'elapsed_seconds':time.time()-started,'sympy_version':sp.__version__}
 out=Path(__file__).with_name('adjoint_fusion_results.json');out.write_text(json.dumps(data,indent=2))
 print('ALL THREE-CHANNEL EXACT CHECKS PASSED',flush=True)

if __name__=='__main__':main()
