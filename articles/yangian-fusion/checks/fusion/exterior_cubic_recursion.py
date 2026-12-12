#!/usr/bin/env python3
"""Exact N6,k3 check of the all-k exterior reflection descent blocks."""
from pathlib import Path
import itertools,json
import numpy as np
import sympy as sp
from fusion_exact import assert_zero,perm_matrix
from exterior_corner_reduction import wedge4_channel


def wedge_generators(N,k):
 labels=list(itertools.combinations(range(N),k));index={q:i for i,q in enumerate(labels)};d=len(labels);rho={}
 for i,j in itertools.product(range(N),repeat=2):
  M=np.zeros((d,d),dtype=np.int64)
  for col,word in enumerate(labels):
   if j not in word:continue
   p=word.index(j);rest=list(word);rest.pop(p)
   if i in rest:continue
   q=sum(x<i for x in rest);target=tuple(sorted(rest+[i]));M[index[target],col]=(-1)**(p+q)
  rho[i,j]=M
 return labels,rho


def main():
 N=6;k=3;labels,rho=wedge_generators(N,k);d=len(labels);n=N-2
 Om=sum((np.kron(rho[i,j],rho[j,i]) for i,j in itertools.product(range(N),repeat=2)),np.zeros((d*d,d*d),dtype=np.int64))
 I=np.eye(d*d,dtype=np.int64);Om2=Om@Om;Om3=Om2@Om
 num1=Om2+6*Om-5*I;num0=Om3+8*Om2-9*Om-36*I
 assert np.all(num1%2==0) and np.all(num0%6==0)
 coeff=[num0//6,num1//2,Om+3*I,I]
 s=sp.symbols('s')
 slabels=list(itertools.combinations(range(n),2));l=len(slabels)
 Q=np.array(wedge4_channel(n,slabels).tolist(),dtype=np.int64);P=np.array(perm_matrix(l,2,0,1).tolist(),dtype=np.int64);Il=np.eye(l*l,dtype=np.int64)
 lower=[2*P,2*Il+P-Q,Il]
 expected_outer=[3*lower[0],lower[0]+3*lower[1],lower[1]+3*lower[2],lower[2]]
 expected_middle=[np.zeros_like(Il),lower[0]+lower[1]+lower[2],lower[1]+2*lower[2],lower[2]]
 ia=[labels.index((0,)+tuple(j+2 for j in word)) for word in slabels]
 ib=[labels.index((1,)+tuple(j+2 for j in word)) for word in slabels]
 aa=[i*d+j for i in ia for j in ia];bb=[i*d+j for i in ib for j in ib];ab=[i*d+j for i in ia for j in ib];ba=[i*d+j for i in ib for j in ia]
 for r,C in enumerate(coeff):
  assert np.array_equal(C[np.ix_(aa,aa)],expected_outer[r]);assert np.array_equal(C[np.ix_(bb,bb)],expected_outer[r])
  assert np.array_equal(C[np.ix_(ab,ab)],expected_middle[r]);assert np.array_equal(C[np.ix_(ba,ba)],expected_middle[r])
  outside=sorted(set(range(d*d))-set(aa));assert not np.any(C[np.ix_(outside,aa)])
  print('PASS N6,k3 outer/middle coefficient',r,flush=True)
 # Verify the three-channel Clebsch-Gordan compression weights exactly.
 lowproj=[sp.Matrix((Il+P))/2-sp.Matrix(Q)/6,sp.Matrix((Il-P))/2,sp.Matrix(Q)/6]
 vals=[3,1,-3,-9];weights=[]
 for r,lam in enumerate(vals):
  mat=I.copy();den=1
  for mu in vals:
   if mu!=lam:mat=mat@(Om-mu*I);den*=lam-mu
  block=sp.Matrix(mat[np.ix_(ab,ab)].tolist())/den
  for q,Lq in enumerate(lowproj):
   w=sp.Rational(q,2*(2*q+1)) if r==q-1 else sp.Rational(1,2) if r==q else sp.Rational(q+1,2*(2*q+1)) if r==q+1 else 0
   assert_zero(Lq*block-w*Lq,'Howe projector weight lowerq'+str(q)+' fullr'+str(r))
   weights.append({'lower_q':q,'full_r':r,'weight':str(w)})
 data={'N':N,'k':k,'W_dimension':d,'lower_space_dimension':l,'full_tensor_dimension':d*d,'corner_dimension':l*l,'Casimir_eigenvalues':vals,'R_coefficients_in_Omega':['(Omega³+8Omega²−9Omega−36I)/6','(Omega²+6Omega−5I)/2','Omega+3I','I'],'outer_identity':'R_k(s)|aa=(s+k)R_(k-1)(s)','middle_identity':'compression_ab R_k(s)=s R_(k-1)(s+1)','projector_weights':weights,'all_coefficient_identities_verified':True}
 Path(__file__).with_name('exterior_cubic_recursion_results.json').write_text(json.dumps(data,indent=2))
 print('ALL N6 CUBIC EXTERIOR RECURSION CHECKS PASSED',flush=True)

if __name__=='__main__':main()
