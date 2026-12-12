#!/usr/bin/env python3
"""Dimension-independent S4 fusion identity and N5 boundary-corner check."""
from pathlib import Path
import json,itertools
import numpy as np
import sympy as sp
from fusion_exact import embedding,perm_matrix,assert_zero


def compose(p,q):return tuple(p[q[i]] for i in range(4))
def mul(A,B):
 out={}
 for p,a in A.items():
  for q,b in B.items():
   r=compose(p,q);out[r]=sp.expand(out.get(r,0)+a*b)
 return {p:a for p,a in out.items() if a!=0}
def add(A,B):
 out=A.copy()
 for p,b in B.items():out[p]=sp.expand(out.get(p,0)+b)
 return {p:a for p,a in out.items() if a!=0}
def scale(A,a):return {p:sp.expand(a*v) for p,v in A.items() if a*v!=0}
def swap(i,j):
 p=list(range(4));p[i],p[j]=p[j],p[i];return tuple(p)


def group_identity():
 s=sp.symbols('s');one={tuple(range(4)):sp.S.One}
 E=scale(mul(add(one,{swap(0,1):-1}),add(one,{swap(2,3):-1})),sp.Rational(1,4))
 E4={p:sp.Rational((-1)**sum(p[i]>p[j] for i in range(4) for j in range(i+1,4)),24) for p in itertools.permutations(range(4))}
 raw=one
 for i,j,d in [(0,3,1),(0,2,0),(1,3,0),(1,2,-1)]:raw=mul(raw,add(scale(one,s+d),{swap(i,j):1}))
 raw=mul(raw,E)
 flip={compose(swap(0,2),swap(1,3)):sp.S.One}
 candidate=add(scale(mul(add(scale(one,s),flip),E),s+2),scale(E4,-6*s))
 residual=add(raw,scale(candidate,-s*(s-1)))
 assert all(sp.expand(a)==0 for a in residual.values())
 print('PASS universal C[S4][s] fusion identity, all24 group coefficients',flush=True)
 return {'group':'S4','coefficient_count':24,'raw_scalar':'s(s-1)','primitive_expression':'(s+2)(sI+P_W)-6s Pi_Lambda4','residual_nonzero_coefficients':0}


def wedge4_channel(N,labels):
 # Delta_(2,2): Λ4V -> Λ2V⊗Λ2V; coefficients are the six shuffle signs.
 quartets=list(itertools.combinations(range(N),4));index={q:i for i,q in enumerate(labels)};d=len(labels)
 delta=sp.zeros(d*d,len(quartets))
 for col,q in enumerate(quartets):
  for take in itertools.combinations(range(4),2):
   rest=tuple(i for i in range(4) if i not in take);perm=take+rest
   sg=(-1)**sum(perm[i]>perm[j] for i in range(4) for j in range(i+1,4))
   a=tuple(q[i] for i in take);b=tuple(q[i] for i in rest)
   delta[index[a]*d+index[b],col]=sg
 assert delta.T*delta==6*sp.eye(len(quartets))
 return sp.SparseMatrix(delta*delta.T)


def model(N=5):
 s,u,v=sp.symbols('s u v');J,D,labels=embedding(N,2,-1);d=J.cols;n=N-2
 Jbig=sp.kronecker_product(J,J);Ji=np.array(Jbig.tolist(),dtype=np.int64)
 words=list(itertools.product(range(N),repeat=4));idx={w:i for i,w in enumerate(words)}
 coeff=[Ji]
 for i,j,delta in [(1,2,-1),(1,3,0),(0,2,0),(0,3,1)]:
  perm=[]
  for w in words:
   q=list(w);q[i],q[j]=q[j],q[i];perm.append(idx[tuple(q)])
  out=[np.zeros_like(Ji) for _ in range(len(coeff)+1)]
  for r,M in enumerate(coeff):out[r+1]+=M;out[r]+=delta*M+M[perm,:]
  coeff=out
 Q=wedge4_channel(N,labels);P=perm_matrix(d,2,0,1);I=sp.eye(d*d)
 expected=[sp.zeros(d*d),-2*P,P-2*I+Q,I+P-Q,I]
 for r,raw in enumerate(coeff):
  assert max(abs(int(x)) for x in raw.flat)<2**32
  compressed=Ji.T@raw;assert np.all(compressed%4==0)
  got=sp.SparseMatrix((compressed//4).tolist())
  assert_zero(got-expected[r],'N'+str(N)+' ambient4cross coefficient '+str(r))
  assert np.array_equal(Ji@(compressed//4),raw)
 B=(s+2)*(s*I+P)-s*Q
 # Actual embeddings a∧S and b∧S, a=e1,b=e2.
 ia=sp.zeros(d,n);ib=sp.zeros(d,n)
 for j in range(n):ia[labels.index((0,j+2)),j]=1;ib[labels.index((1,j+2)),j]=1
 aa=sp.kronecker_product(ia,ia);bb=sp.kronecker_product(ib,ib);ab=sp.kronecker_product(ia,ib);ba=sp.kronecker_product(ib,ia)
 p=perm_matrix(n,2,0,1);ilow=sp.eye(n*n);r=s*ilow+p
 assert_zero(B*aa-aa*((s+2)*r),'outer a-a R restriction')
 assert_zero(B*bb-bb*((s+2)*r),'outer b-b R restriction')
 assert_zero(ab.T*B*ab-s*((s+1)*ilow+p),'ordered a-b middle block')
 assert_zero(ba.T*B*ba-s*((s+1)*ilow+p),'ordered b-a middle block')
 # One noncommuting exact M,N pair, with BOTH spectral variables retained.
 M=sp.Matrix([[1,2,0],[0,1,3],[1,0,2]]);Nmat=sp.Matrix([[0,1,2],[3,0,1],[1,2,0]])
 assert n==3 and M*Nmat!=Nmat*M
 Tu=ia*M*ib.T;Tv=ia*Nmat*ib.T
 X=sp.kronecker_product(Tu,sp.eye(d));Y=sp.kronecker_product(sp.eye(d),Tv)
 large=B.subs(s,u-v)*X*B.subs(s,u+v)*Y-Y*B.subs(s,u+v)*X*B.subs(s,u-v)
 m1=sp.kronecker_product(M,sp.eye(n));m2=sp.kronecker_product(sp.eye(n),Nmat)
 small=r.subs(s,u-v)*m1*r.subs(s,u+v+1)*m2-m2*r.subs(s,u+v+1)*m1*r.subs(s,u-v)
 assert_zero(large-(u+v)*(u-v+2)*aa*small*bb.T,'full N5 all-u-v corner factorization for noncommuting M,N')
 return {'N':N,'ambient_dimension':N**4,'fused_dimension':d*d,'spectator_dimension':n,'C4_rank':int(Q.rank()),'all_four_cross_coefficients_verified':True,'all_bulk_corner_blocks_verified':True,'full_two_variable_residual_verified':True,'M':M.tolist(),'N':Nmat.tolist()}


def main():
 data={'universal_identity':group_identity(),'N5':model()}
 Path(__file__).with_name('exterior_corner_reduction_results.json').write_text(json.dumps(data,indent=2,default=str))
 print('ALL EXTERIOR CORNER REDUCTION CHECKS PASSED',flush=True)

if __name__=='__main__':main()
