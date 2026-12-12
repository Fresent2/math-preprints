#!/usr/bin/env python3
"""First jets recover the hidden21-dimensional Yangian subquotients."""
from pathlib import Path
import json,sympy as sp
from adjoint_tensor_analysis import data_objects
from fusion_exact import assert_zero,perm_matrix


def main():
 data,s,F,coeff,comm,names,A,B,incs,mus,cubic=data_objects()
 P=perm_matrix(8,2,0,1);G=P*F.subs(s,-s)*P
 h=(9-s*s)*(s*s-1)**2;Q=comm[0]+comm[2]+comm[3];Q0=sp.kronecker_product(sp.eye(3),Q)
 AB=A*B;BA=B*A;records=[]
 for val in [-1,1]:
  F1=F.diff(s).subs(s,val);G1=G.diff(s).subs(s,val)
  deltaF=sp.SparseMatrix(Q*F1*Q);deltaG=sp.SparseMatrix(Q*G1*Q)
  t=sp.symbols('t');h0=sp.expand(h.subs(s,val+t)).coeff(t,2);assert h0==32
  assert_zero(deltaG*deltaF-32*Q,'derivative reverse composition at '+str(val))
  assert_zero(deltaF*deltaG-32*Q,'derivative forward composition at '+str(val))
  sf=AB-val*A;st=BA-val*A;DF=sp.kronecker_product(sp.eye(3),deltaF);DG=sp.kronecker_product(sp.eye(3),deltaG)
  assert_zero(Q0*(DF*sf-st*DF)*Q0,'all-z quotient intertwining of first jet at '+str(val))
  assert_zero(Q0*(DG*st-sf*DG)*Q0,'all-z reverse quotient intertwining at '+str(val))
  fs=[];gs=[]
  for i in [0,2,3]:
   dim=sp.trace(comm[i]);f=sp.simplify(sp.trace(comm[i]*F1)/dim);g=sp.simplify(sp.trace(comm[i]*G1)/dim)
   assert_zero(comm[i]*F1*comm[i]-f*comm[i],'deltaF on '+names[i]+' at '+str(val))
   assert_zero(comm[i]*G1*comm[i]-g*comm[i],'deltaG on '+names[i]+' at '+str(val))
   fs.append(int(f));gs.append(int(g))
  print('JET MAPS',val,'deltaF',fs,'deltaG',gs,'composition',h0,flush=True)
  records.append({'s0':val,'middle_GL_types':['1','10','10bar'],'deltaF_scalars':fs,'deltaG_scalars':gs,'composition_scalar':int(h0)})
 Path(__file__).with_name('adjoint_derivative_descent_results.json').write_text(json.dumps({'coefficient_convention':'F(s0+t)=F0+tF1+t²F2+...; G(s)=P F(-s)P, so G1=-P F_prime(-s0)P','results':records},indent=2))
 print('ALL FIRST-JET DESCENT CHECKS PASSED')

if __name__=='__main__':main()
