#!/usr/bin/env python3
"""Genuine 3-by-3 fundamental fusion for gl3 W_(2,1) tensor itself.

All polynomial operations are performed in integer coefficient matrices; every
integer bound is checked before and after products. No numerical tolerances.
"""
from pathlib import Path
import itertools,json,math,time,functools
import numpy as np
import sympy as sp
from fusion_exact import E,perm_matrix,assert_zero
from adjoint_fusion_exact import adjoint_reps


def int_array(M):
    assert all(x.q==1 for x in M)
    a=np.array(M.tolist(),dtype=np.int64)
    assert max(abs(int(x)) for x in a.flat)<2**50
    return a


def safe_product(A,B):
    bound=A.shape[1]*max(abs(int(x)) for x in A.flat)*max(abs(int(x)) for x in B.flat)
    assert bound<2**62,('int64 safety bound',bound)
    return A@B


def main():
 started=time.time();N=3
 words=list(itertools.product(range(N),repeat=3));idx={w:i for i,w in enumerate(words)}
 Esym=sp.zeros(27)
 for p in itertools.permutations(range(3)):
  for c,w in enumerate(words):Esym[idx[tuple(w[i] for i in p)],c]+=sp.Rational(1,6)
 Ehook=(sp.eye(27)+perm_matrix(N,3,0,1))/2-Esym
 assert Ehook.rank()==8
 J=sp.SparseMatrix.hstack(*[sp.SparseMatrix(v) for v in (6*Ehook).columnspace()])
 D=sp.SparseMatrix((J.T*J).inv()*J.T)
 reps={}
 for i in range(N):
  for j in range(N):
   G=sum((sp.kronecker_product(*[E(N,i,j) if a==q else sp.eye(N) for a in range(3)]) for q in range(3)),sp.zeros(27))
   reps[i,j]=sp.SparseMatrix(D*G*J)
   assert_zero(G*J-J*reps[i,j],'hook gl generator '+str((i,j)))
 # Establish all-z evaluation at parameter b, string (b,b−1,b+1).
 x=sp.symbols('x');q=[0,-1,1]
 J0=sp.kronecker_product(sp.eye(N),J);L=J0
 for j in range(2,-1,-1):L=(x-q[j])*L+perm_matrix(N,4,0,j+1)*L
 C=sp.zeros(24)
 for i in range(N):
  for j in range(N):C+=sp.kronecker_product(E(N,i,j),reps[j,i])
 assert_zero(L-J0*((x*x-1)*(x*sp.eye(24)+C)),'hook string exact evaluation')
 # Solve gl-equivariant H: hook coordinates -> det⊗adjoint coordinates.
 adj,labels=adjoint_reps();I8=sp.eye(8)
 eq=[]
 for i,j in [(0,1),(1,0),(1,2),(2,1),(0,0),(1,1)]:
  eq.append(sp.kronecker_product(reps[i,j].T,I8)-sp.kronecker_product(I8,adj[i,j]))
 system=sp.SparseMatrix.vstack(*[sp.SparseMatrix(e) for e in eq]);ns=system.nullspace();assert len(ns)==1
 H=sp.Matrix(8,8,lambda i,j:ns[0][j*8+i]);assert H.det()!=0
 for i in range(N):
  for j in range(N):assert_zero(adj[i,j]*H-H*reps[i,j],'hook-adjoint identification '+str((i,j)))
 # Use integral embedding in the adjoint basis from the outset.
 J=sp.SparseMatrix(J*H.inv());den=sp.ilcm(*[a.q for a in J]);J=J*den
 D=sp.SparseMatrix((J.T*J).inv()*J.T)
 dden=sp.ilcm(*[a.q for a in D]);Di=int_array(dden*D)
 Jbig=int_array(sp.kronecker_product(J,J));Dbig=np.kron(Di,Di)
 words6=list(itertools.product(range(N),repeat=6));idx6={w:i for i,w in enumerate(words6)}
 coeff=[Jbig.copy()]
 print('FUSION initial shape',Jbig.shape,'D denominator',dden,flush=True)
 # Move last source strand through right block, then middle, then first.
 for i in [2,1,0]:
  for j in [3,4,5]:
   delta=q[j-3]-q[i]
   perm=[]
   for w in words6:
    v=list(w);v[i],v[j]=v[j],v[i];perm.append(idx6[tuple(v)])
   out=[np.zeros_like(Jbig) for _ in range(len(coeff)+1)]
   for degree,M in enumerate(coeff):
    out[degree+1]+=M
    out[degree]+=delta*M+M[perm,:]
   coeff=out
   assert max(max(abs(int(v)) for v in M.flat) for M in coeff)<2**50
   print('FUSION factor',i,j,'shift',delta,'degree',len(coeff)-1,flush=True)
 denom=int(dden**2);Rcoeff=[]
 for degree,M in enumerate(coeff):
  Rint=safe_product(Dbig,M)
  assert np.array_equal(safe_product(Jbig,Rint),denom*M),('fusion image invariance',degree)
  Rcoeff.append(sp.SparseMatrix(Rint.tolist())/denom)
 print('PASS full fusion-image invariance all polynomial coefficients',flush=True)
 s=sp.symbols('s');R=sp.zeros(64)
 for r,M in enumerate(Rcoeff):R+=M*s**r
 # Compute exact common polynomial scalar; retain its zeros in audit.
 nz=[sp.Poly(x,s) for x in R if x!=0]
 gcd=functools.reduce(sp.gcd,nz).monic().as_expr()
 print('RAW COMMON FACTOR',sp.factor(gcd),flush=True)
 F=sp.SparseMatrix(64,64,{(i,j):sp.cancel(v/gcd) for (i,j),v in R.todok().items()})
 degree=int(max(sp.degree(v,s) for v in F if v!=0))
 print('PRIMITIVE DEGREE',degree,flush=True)
 # Complete first-auxiliary intertwining, all z and s coefficients.
 A=sp.zeros(192);B=sp.zeros(192)
 for i in range(N):
  for j in range(N):
   A+=sp.kronecker_product(E(N,i,j),adj[j,i],I8)
   B+=sp.kronecker_product(E(N,i,j),I8,adj[j,i])
 A=sp.SparseMatrix(A);B=sp.SparseMatrix(B);AB=A*B;BA=B*A
 Fc=[sp.SparseMatrix(F.applyfunc(lambda v:sp.Poly(v,s).nth(r))) for r in range(degree+1)]
 prev=sp.zeros(192)
 for r,M in enumerate(Fc):
  T=sp.kronecker_product(sp.eye(N),M)
  assert_zero(T*(A+B)-(A+B)*T,'8x8 level-one coefficient '+str(r))
  assert_zero(T*AB-BA*T-prev*A+A*prev,'8x8 level-two coefficient '+str(r))
  prev=T
 assert_zero(-prev*A+A*prev,'8x8 top s coefficient')
 # Multiplicity maps: bracket and traceless Jordan product on sl3.
 basis=[E(N,i,j) for i in range(N) for j in range(N) if i!=j]+[E(N,0,0)-E(N,1,1),E(N,1,1)-E(N,2,2)]
 def coords(X):return sp.Matrix([X[i,j] for i in range(N) for j in range(N) if i!=j]+[X[0,0],-X[2,2]])
 muF=sp.Matrix.hstack(*[coords(X*Y-Y*X) for X in basis for Y in basis])
 muD=sp.Matrix.hstack(*[coords(X*Y+Y*X-sp.Rational(2,3)*sp.trace(X*Y)*sp.eye(N)) for X in basis for Y in basis])
 G=sp.Matrix(8,8,lambda i,j:sp.trace(basis[i]*basis[j]));G2inv=sp.kronecker_product(G.inv(),G.inv())
 embeds=[]
 for name,mu in [('f',muF),('d',muD)]:
  inc=G2inv*mu.T*G;norm=sp.trace(mu*inc)/8
  assert_zero(mu*inc-norm*I8,name+' normalization')
  inc=inc/norm;embeds.append(inc)
  assert_zero(mu*inc-I8,name+' normalized embedding')
 assert_zero(muF*embeds[1],'f kills symmetric copy')
 assert_zero(muD*embeds[0],'d kills antisymmetric copy')
 block=sp.zeros(2)
 for i,mu in enumerate([muF,muD]):
  for j,inc in enumerate(embeds):
   mat=mu*F*inc;val=sp.factor(sp.trace(mat)/8);block[i,j]=val
   assert_zero(mat-val*I8,'adjoint multiplicity coefficient '+str((i,j)))
 print('ADJOINT MULTIPLICITY BLOCK',block,flush=True)
 print('ADJOINT BLOCK DETERMINANT',sp.factor(block.det()),flush=True)
 assert block[0,1]!=0 and block[1,0]!=0
 # Highest 27 channel E13⊗E13.
 h=labels.index('E13');v=sp.zeros(64,1);v[h*8+h]=1
 rho27=sp.factor((F*v)[h*8+h]);assert_zero(F*v-rho27*v,'27-channel eigenvalue')
 # Singlet embedding: invariant trace pairing inverse.
 sing=sp.Matrix([G.inv()[i,j] for i in range(8) for j in range(8)])
 rs=next(i for i,v in enumerate(sing) if v!=0)
 rho1=sp.factor((F*sing)[rs]/sing[rs]);assert_zero(F*sing-rho1*sing,'singlet eigenvalue')
 # Find highest weight vectors for remaining 10 and 10bar by exact raising/weights.
 total={ij:sp.kronecker_product(adj[ij],I8)+sp.kronecker_product(I8,adj[ij]) for ij in adj}
 eigenvalues={'27':str(rho27),'1':str(rho1)}
 for name,wt in [('10',(4,1,1)),('10bar',(3,3,0))]:
  hs=sp.Matrix.vstack(total[0,1],total[1,2],*[total[i,i]-wt[i]*sp.eye(64) for i in range(3)])
  null=hs.nullspace();assert len(null)==1
  vec=null[0];pos=next(i for i,x in enumerate(vec) if x!=0)
  eig=sp.factor((F*vec)[pos]/vec[pos]);assert_zero(F*vec-eig*vec,name+' eigenvalue');eigenvalues[name]=str(eig)
 print('SCALAR CHANNEL EIGENVALUES',eigenvalues,flush=True)
 # Exact ranks at every root of determinant from scalar channels and block.
 det=sp.factor(rho27**27*rho1*sp.sympify(eigenvalues['10'])**10*sp.sympify(eigenvalues['10bar'])**10*block.det()**8)
 roots=sorted(sp.solve(det,s),key=lambda a:float(sp.re(a)))
 ranks=[]
 for root in roots:
  rr=F.subs(s,root).rank();mr=block.subs(s,root).rank()
  print('SINGULAR RANK',root,rr,'multiplicity rank',mr,flush=True)
  ranks.append({'s':str(root),'rank':rr,'adjoint_multiplicity_rank':mr})
 # Store exact matrices as JSON lists of strings for portable recovery.
 out=Path(__file__).with_name('adjoint_tensor_fusion_results.json')
 data={'module':'gl3 highest weight (2,1,0), det⊗adjoint','fundamental_string_shifts':q,'raw_common_factor':str(sp.factor(gcd)),'primitive_degree':degree,'scalar_channel_eigenvalues':eigenvalues,'adjoint_block_basis':['normalized bracket embedding','normalized traceless Jordan embedding'],'adjoint_block':[[str(sp.factor(block[i,j])) for j in range(2)] for i in range(2)],'adjoint_block_determinant':str(sp.factor(block.det())),'determinant':str(det),'singularities':ranks,'primitive_matrix_coefficients':[[[str(M[i,j]) for j in range(64)] for i in range(64)] for M in Fc],'elapsed_seconds':round(time.time()-started,3),'sympy_version':sp.__version__}
 out.write_text(json.dumps(data,indent=2))
 print('ALL MULTIPLICITY FUSION CHECKS PASSED',flush=True)

if __name__=='__main__':main()
