#!/usr/bin/env python3
"""Exact scalar-endomorphism certificates for the four resonant 8x8 modules."""
from pathlib import Path
import sys,json,time
import sympy as S
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fusion'))
from adjoint_tensor_analysis import data_objects

start=time.time()
data,s,F,coeff,comm,names,A,B,incs,mus,cv=data_objects()
AB=S.SparseMatrix(A*B)
Ts=[S.SparseMatrix(S.kronecker_product(S.eye(3),C)) for C in comm]
result=[]
for val in [-3,-1,1,3]:
 H=AB-val*A
 rows={}
 for col,T in enumerate(Ts):
  C=S.SparseMatrix(T*H-H*T)
  for pos,x in C.todok().items():rows.setdefault(pos,[S.S.Zero]*8)[col]=x
 unique=[];seen=set()
 for row in rows.values():
  pivot=next(x for x in row if x!=0)
  rr=tuple(x/pivot for x in row)
  if rr not in seen:seen.add(rr);unique.append(rr)
 M=S.Matrix(unique)
 rank=M.rank();assert rank==7
 rr=list(M.T.rref()[1]);cc=list(M[rr,:].rref()[1]);minor=S.factor(M[rr,cc].det());assert minor!=0
 # Identity in the named invariant basis.
 ident=S.Matrix([1,1,1,1,1,0,0,1]);assert M*ident==S.zeros(M.rows,1)
 item={'s':val,'endomorphism_dimension':1,'constraint_matrix':[[str(x) for x in row] for row in unique],'rows':rr,'columns':cc,'nonzero_minor':str(minor),'identity_vector':[str(x) for x in ident]}
 result.append(item)
 print('ENDOMORPHISM',val,'dimension1','minor',minor,flush=True)
Path(__file__).with_name('adjoint_endomorphism_certificate.json').write_text(json.dumps({'certificates':result,'elapsed_seconds':round(time.time()-start,3)},indent=2)+'\n')
print('ALL FOUR RESONANT MODULES ARE INDECOMPOSABLE',flush=True)
