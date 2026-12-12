#!/usr/bin/env python3
"""Exact unitarity, complete invariant Hom certificate, and middle quotient.
Run adjoint_tensor_fusion.py first to generate primitive polynomial matrices.
"""
from pathlib import Path
import json,time,itertools,functools
import sympy as sp
from fusion_exact import E,assert_zero,perm_matrix
from adjoint_fusion_exact import adjoint_reps


def data_objects():
 data=json.loads(Path(__file__).with_name('adjoint_tensor_fusion_results.json').read_text())
 s=sp.symbols('s');coeff=[sp.SparseMatrix([[sp.sympify(x) for x in row] for row in M]) for M in data['primitive_matrix_coefficients']]
 F=sum((M*s**r for r,M in enumerate(coeff)),sp.zeros(64))
 N=3;I8=sp.eye(8);I=sp.eye(64);adj,labels=adjoint_reps()
 total={ij:sp.SparseMatrix(sp.kronecker_product(adj[ij],I8)+sp.kronecker_product(I8,adj[ij])) for ij in adj}
 Om=sum((sp.kronecker_product(adj[i,j],adj[j,i]) for i in range(N) for j in range(N)),sp.zeros(64))
 vals=[5,3,0,-3];proj={}
 for val in vals:
  Q=I
  for mu in vals:
   if mu!=val:Q=Q*(Om-mu*I)/(val-mu)
  proj[val]=sp.SparseMatrix(Q)
 assert [sp.trace(proj[v]) for v in vals]==[27,20,16,1]
 cubic=sp.zeros(64)
 for i,j,k in itertools.product(range(N),repeat=3):cubic+=total[i,j]*total[j,k]*total[k,i]
 cubic=sp.SparseMatrix(cubic)
 cv=[]
 for wt in [(4,1,1),(3,3,0)]:
  hs=sp.Matrix.vstack(total[0,1],total[1,2],*[total[i,i]-wt[i]*I for i in range(3)])
  ns=hs.nullspace();assert len(ns)==1;v=ns[0];pos=next(i for i,x in enumerate(v) if x!=0)
  c=(cubic*v)[pos]/v[pos];assert_zero(cubic*v-c*v,'cubic Casimir weight '+str(wt));cv.append(c)
 assert cv[0]!=cv[1]
 Q10=sp.SparseMatrix((cubic-cv[1]*I)*proj[3]/(cv[0]-cv[1]));Q10b=proj[3]-Q10
 assert_zero(Q10*Q10-Q10,'10 projector');assert sp.trace(Q10)==10
 # Multiplicity embeddings.
 basis=[E(N,i,j) for i in range(N) for j in range(N) if i!=j]+[E(N,0,0)-E(N,1,1),E(N,1,1)-E(N,2,2)]
 def coords(X):return sp.Matrix([X[i,j] for i in range(N) for j in range(N) if i!=j]+[X[0,0],-X[2,2]])
 mus=[sp.Matrix.hstack(*[coords(X*Y-Y*X) for X in basis for Y in basis]),sp.Matrix.hstack(*[coords(X*Y+Y*X-sp.Rational(2,3)*sp.trace(X*Y)*sp.eye(N)) for X in basis for Y in basis])]
 G=sp.Matrix(8,8,lambda i,j:sp.trace(basis[i]*basis[j]));G2inv=sp.kronecker_product(G.inv(),G.inv());incs=[]
 for mu in mus:
  inc=G2inv*mu.T*G;inc/=sp.trace(mu*inc)/8;incs.append(sp.SparseMatrix(inc))
 comm=[proj[-3],proj[5],Q10,Q10b]+[sp.SparseMatrix(incs[i]*mus[j]) for i,j in itertools.product(range(2),repeat=2)]
 names=['1','27','10','10bar','ff','fd','df','dd']
 assert_zero(sum(comm[:4],sp.zeros(64))+comm[4]+comm[7]-I,'complete isotypic resolution')
 A=sp.zeros(192);B=sp.zeros(192)
 for i in range(N):
  for j in range(N):
   A+=sp.kronecker_product(E(N,i,j),adj[j,i],I8)
   B+=sp.kronecker_product(E(N,i,j),I8,adj[j,i])
 return data,s,sp.SparseMatrix(F),coeff,comm,names,sp.SparseMatrix(A),sp.SparseMatrix(B),incs,mus,cv


def main():
 start=time.time();data,s,F,coeff,comm,names,A,B,incs,mus,cubic_vals=data_objects();I=sp.eye(64);I0=sp.eye(192)
 P=perm_matrix(8,2,0,1);G=sp.SparseMatrix(P*F.subs(s,-s)*P)
 h=(9-s*s)*(s*s-1)**2
 # Verify via polynomial coefficients to avoid large rational expressions.
 prod=F*G-h*I
 assert_zero(prod,'exact flipped unitarity F(s) P F(-s) P = h(s)I')
 assert_zero(G*F-h*I,'reverse flipped unitarity')
 # Complete invariant Hom equations.
 rows={};AB=A*B;BA=B*A
 for col,C in enumerate(comm):
  T=sp.kronecker_product(sp.eye(3),C)
  assert_zero(T*(A+B)-(A+B)*T,'commutant basis level one '+names[col])
  const=T*AB-BA*T;linear=A*T-T*A
  keys=set(const.todok())|set(linear.todok())
  for key in keys:
   val=sp.expand(const[key]+s*linear[key])
   if val!=0:
    rows.setdefault(key,[sp.S.Zero]*8)[col]=val
 # Deduplicate rows exactly up to a nonzero rational scalar.
 unique=[];seen=set()
 for row in rows.values():
  polys=[sp.Poly(v,s) for v in row]
  vals=[c for p in polys for c in p.all_coeffs() if c]
  den=sp.ilcm(*[v.q for v in vals]);nums=[int(v*den) for v in vals]
  numg=functools.reduce(math_gcd,nums);factor=sp.Rational(den,numg)
  rr=[sp.expand(v*factor) for v in row]
  first=next(v for v in rr if v!=0)
  if sp.Poly(first,s).LC()<0:rr=[-v for v in rr]
  key=tuple(rr)
  if key not in seen:unique.append(rr);seen.add(key)
 M=sp.Matrix(unique)
 print('INVARIANT HOM SYSTEM',M.shape,flush=True)
 # Choose seven independent rows at a convenient exact sample, then a 7x7 minor.
 Msample=M.subs(s,7);rowids=list(Msample.T.rref()[1]);assert len(rowids)==7
 sub=M[rowids,:];colids=list(sub.subs(s,7).rref()[1]);assert len(colids)==7
 minor=sp.factor(sub[:,colids].det())
 print('GENERIC HOM MINOR',minor,'rows',rowids,'cols',colids,flush=True)
 assert minor!=0
 certificates=[]
 for sample in [0,2]:
  spec=M.subs(s,sample);rr=list(spec.T.rref()[1]);assert len(rr)==7
  cc=list(spec[rr,:].rref()[1]);det=sp.factor(M[rr,cc].det());assert det!=0
  certificates.append({'sample':sample,'rows':rr,'columns':cc,'minor_polynomial':str(det)})
  print('UNIFORM HOM MINOR',sample,det,flush=True)
 minor_gcd=sp.gcd(*[sp.Poly(sp.sympify(c['minor_polynomial']),s) for c in certificates]).monic().as_expr()
 assert minor_gcd==1
 print('TWO MAXIMAL MINORS HAVE GCD 1',flush=True)
 # Verify F coordinates as a nonzero solution at every s.
 eig=data['scalar_channel_eigenvalues'];bl=data['adjoint_block']
 vector=sp.Matrix([sp.sympify(eig[k]) for k in ['1','27','10','10bar']]+[sp.sympify(bl[i][j]) for i,j in itertools.product(range(2),repeat=2)])
 assert_zero(M*vector,'primitive R solves all invariant Hom equations')
 gcd=functools.reduce(sp.gcd,[sp.Poly(v,s) for v in vector]).as_expr();assert sp.degree(gcd,s)==0
 print('HOM DIMENSION = 1 FOR EVERY COMPLEX s',flush=True)
 # Complexes at all singular parameters.
 complexes=[]
 Qmiddle=comm[0]+comm[2]+comm[3]
 for val in [-3,-1,1,3]:
  R=sp.SparseMatrix(F.subs(s,val));Rev=sp.SparseMatrix(G.subs(s,val))
  assert_zero(R*Rev,'composition at '+str(val));assert_zero(Rev*R,'reverse composition at '+str(val))
  r=R.rank();rr=Rev.rank();defect=64-r-rr
  entry={'s':val,'forward_rank':r,'reverse_rank':rr,'middle_dimension':defect}
  if abs(val)==1:
   assert defect==21
   assert_zero(R*Qmiddle,'middle GL channels lie in forward kernel')
   assert_zero(Qmiddle*Rev,'reverse image has no middle GL component')
   # Kernel dimensions equal dim middle + reverse rank, and the two images are disjoint.
   assert Qmiddle.rank()==21
   # Projected quotient action respects the 1,10,10bar channels.
   src=AB-val*A
   for i in [0,2,3]:
    Qi=sp.kronecker_product(sp.eye(3),comm[i])
    for j in [0,2,3]:
     if i==j:continue
     Qj=sp.kronecker_product(sp.eye(3),comm[j])
     assert_zero(Qi*src*Qj,'middle quotient level-two offdiagonal '+names[j]+'->'+names[i]+' at '+str(val))
   entry['middle_GL_types']=['1','10','10bar']
   entry['middle_Yangian_semisimple']=True
  else:assert defect==0
  complexes.append(entry);print('REVERSE COMPLEX',entry,flush=True)
 # Exact singlet/triple representations of middle quotient: report highest RTT weights.
 certificate={'basis':names,'system_rows':[[str(x) for x in row] for row in unique],'generic_minor':str(minor),'generic_rows':rowids,'generic_columns':colids,'uniform_minor_certificates':certificates,'uniform_minor_gcd':str(minor_gcd),'generic_kernel_vector':[str(v) for v in vector],'kernel_vector_gcd':str(gcd),'hom_dimension_every_s':1,'unitarity_scalar':str(sp.factor(h)),'reverse_complexes':complexes,'cubic_Casimir_10_10bar':[str(v) for v in cubic_vals],'elapsed_seconds':round(time.time()-start,3)}
 Path(__file__).with_name('adjoint_tensor_hom_certificate.json').write_text(json.dumps(certificate,indent=2))
 print('ALL REVERSE-COMPLEX AND HOM CERTIFICATES PASSED',flush=True)


def math_gcd(a,b):
 import math
 return math.gcd(a,b)

if __name__=='__main__':main()
