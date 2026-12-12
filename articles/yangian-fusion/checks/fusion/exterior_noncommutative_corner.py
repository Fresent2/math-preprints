#!/usr/bin/env python3
"""Shared two-dimensional boundary space: exact coefficient-order check."""
from pathlib import Path
import json,sympy as sp
from fusion_exact import E,perm_matrix,assert_zero
from exterior4_meromorphic_partners import setup


def main():
 u,v,s=sp.symbols('u v s');Rbig,_=setup();I6=sp.eye(6);I2=sp.eye(2)
 X=sp.Matrix([[0,1],[0,0]]);Y=sp.Matrix([[0,0],[1,0]]);Z=sp.diag(1,-1)
 def blocks(w):return [[I2+w*Z,X+w*Y],[Y+Z,(w+2)*I2+X]]
 bu=blocks(u);bv=blocks(v)
 # All matrices use ordering auxiliary1,auxiliary2,shared boundary.
 big1=sp.zeros(72);big2=sp.zeros(72);small1=sp.zeros(8);small2=sp.zeros(8)
 for i in range(2):
  for j in range(2):
   tij=E(6,i+1,j+3)
   big1+=sp.kronecker_product(tij,I6,bu[i][j])
   big2+=sp.kronecker_product(I6,tij,bv[i][j])
   small1+=sp.kronecker_product(E(2,i,j),I2,bu[i][j])
   small2+=sp.kronecker_product(I2,E(2,i,j),bv[i][j])
 comm=small1*small2-small2*small1
 assert any(sp.expand(x)!=0 for x in comm)
 witness=next((i,j,str(sp.factor(x))) for (i,j),x in sp.SparseMatrix(comm).todok().items() if sp.expand(x)!=0)
 rm=sp.kronecker_product(Rbig(u-v),I2);rp=sp.kronecker_product(Rbig(u+v),I2)
 large=rm*big1*rp*big2-big2*rp*big1*rm
 p=perm_matrix(2,2,0,1);il=sp.eye(4)
 lm=sp.kronecker_product((u-v)*il+p,I2);lp=sp.kronecker_product((u+v+1)*il+p,I2)
 small=lm*small1*lp*small2-small2*lp*small1*lm
 assert any(sp.expand(x)!=0 for x in small)
 ia=sp.zeros(6,2);ib=sp.zeros(6,2)
 ia[1,0]=ia[2,1]=1;ib[3,0]=ib[4,1]=1
 left=sp.kronecker_product(ia,ia,I2);right=sp.kronecker_product(ib.T,ib.T,I2)
 assert_zero(large-(u+v)*(u-v+2)*left*small*right,'full noncommutative shared-boundary corner identity')
 data={'N':4,'k':2,'boundary_dimension':2,'large_matrix_dimension':72,'lower_matrix_dimension':8,'spectral_variables':['u','v'],'shared_boundary_commutator_nonzero':True,'commutator_witness':list(witness),'lower_residual_nonzero':True,'all_polynomial_coefficients_zero_in_factorization_difference':True,'scope':'operator-valued M, with fundamental K=J tensor I_boundary; numerical lower classification is not asserted for noncommuting coefficients'}
 Path(__file__).with_name('exterior_noncommutative_corner_results.json').write_text(json.dumps(data,indent=2))
 print('PASS noncommuting auxiliary coefficients use one shared boundary space, not separate copies')
 print('COMMUTATOR WITNESS',witness)
 print('ALL NONCOMMUTATIVE CORNER CHECKS PASSED')

if __name__=='__main__':main()
