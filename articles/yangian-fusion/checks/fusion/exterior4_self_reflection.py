#!/usr/bin/env python3
"""Actual Λ²C4 fused R and full self-reflection of rank-one partner blocks."""
from pathlib import Path
import json,itertools,functools
import sympy as sp
from fusion_exact import embedding,perm_matrix,assert_zero


def main():
 N=4;s,u,v=sp.symbols('s u v')
 J,D,labels=embedding(N,2,-1);J2=sp.SparseMatrix(sp.kronecker_product(J,J));D2=sp.SparseMatrix(sp.kronecker_product(D,D))
 # Actual crossing of strings (a,a+1) and (b,b+1), s=b-a.
 coeff=[J2]
 for i,j,delta in [(1,2,-1),(1,3,0),(0,2,0),(0,3,1)]:
  P=perm_matrix(N,4,i,j);out=[sp.zeros(256,36) for _ in range(len(coeff)+1)]
  for k,M in enumerate(coeff):out[k+1]+=M;out[k]+=delta*M+P*M
  coeff=[sp.SparseMatrix(M) for M in out]
 raw=sp.zeros(36)
 for k,M in enumerate(coeff):
  Rk=D2*M;assert_zero(M-J2*Rk,'wedge2-wedge2 fusion invariance coefficient '+str(k));raw+=Rk*s**k
 gcd=functools.reduce(sp.gcd,[sp.Poly(x,s) for x in raw if x!=0]).monic().as_expr()
 F=sp.SparseMatrix(raw.applyfunc(lambda x:sp.cancel(x/gcd)))
 # Volume-form Gram on (12,13,14,23,24,34).
 B=sp.zeros(6)
 for i,a in enumerate(labels):
  for j,b in enumerate(labels):
   word=a+b
   if len(set(word))==4:
    parity=sum(word[x]>word[y] for x in range(4) for y in range(x+1,4))
    B[i,j]=(-1)**parity
 assert B*B==sp.eye(6)
 om=sp.Matrix([B.inv()[i,j] for i in range(6) for j in range(6)]);ep=sp.Matrix([[B[i,j] for i in range(6) for j in range(6)]])
 C=sp.SparseMatrix(om*ep);P=perm_matrix(6,2,0,1);I=sp.eye(36)
 assert C.rank()==1 and C*C==6*C
 candidate=(s+2)*(s*I+P)-s*C
 assert_zero(F-candidate,'genuine primitive R=(s+2)(sI+P)-sC_volume')
 print('RAW COMMON FACTOR',sp.factor(gcd),flush=True)
 a,b,c,d=sp.symbols('a b c d');M=sp.Matrix([[a,b],[c,d]])
 # J=E12, spectators e3,e4; T:e23,e24 -> e13,e14 with matrix M.
 T=sp.zeros(6)
 Wa=[labels.index((0,2)),labels.index((0,3))];Wb=[labels.index((1,2)),labels.index((1,3))]
 for i in range(2):
  for j in range(2):T[Wa[i],Wb[j]]=M[i,j]
 assert T*T==sp.zeros(6)
 X=sp.kronecker_product(T,sp.eye(6));Y=sp.kronecker_product(sp.eye(6),T)
 Rm=F.subs(s,u-v);Rp=F.subs(s,u+v)
 residual=sp.SparseMatrix(Rm*X*Rp*Y-Y*Rp*X*Rm)
 factors=sorted(set(str(sp.factor(x)) for x in residual if sp.expand(x)!=0))
 print('NONZERO RESIDUAL FACTOR TYPES',len(factors),flush=True)
 generators=[]
 for x in residual:
  if x==0:continue
  generators.extend(sp.Poly(x,u,v).coeffs())
 gb=sp.groebner(generators,a,b,c,d)
 print('CONSTANT M GROEBNER BASIS',list(gb),flush=True)
 cases={'identity':sp.eye(2),'diag_1_2':sp.diag(1,2),'E12':sp.Matrix([[0,1],[0,0]]),'E11':sp.diag(1,0),'diag_1_minus1':sp.diag(1,-1),'generic_traceless':sp.Matrix([[a,b],[c,-a]])}
 results=[]
 for name,mm in cases.items():
  subs=dict(zip([a,b,c,d],list(mm)));rr=residual.subs(subs)
  nz=[(i,j,sp.factor(x)) for (i,j),x in rr.todok().items() if sp.expand(x)!=0]
  print('SELF-REFLECTION',name,'PASS' if not nz else 'FAIL','witness',nz[0] if nz else None,flush=True)
  results.append({'name':name,'satisfies':not nz,'witness':[nz[0][0],nz[0][1],str(nz[0][2])] if nz else None})
 expected=[(a+d)*(a-d),(a+d)*b,(a+d)*c]
 eg=sp.groebner(expected,a,b,c,d)
 assert list(gb)==list(eg)
 # Equivalent invariant condition: M² is a scalar2×2 matrix.
 assert_zero(M*M-sp.trace(M*M)/2*sp.eye(2)-sp.Matrix([[(a+d)*(a-d)/2,(a+d)*b],[(a+d)*c,-(a+d)*(a-d)/2]]),'invariant constant-M criterion')
 data={'module':'wedge²C4','basis':[list(x) for x in labels],'volume_Gram':[[str(x) for x in B.row(i)] for i in range(6)],'raw_common_factor':str(sp.factor(gcd)),'primitive_R':'(s+2)(sI+P6)-sC_B','constant_M_ideal':[str(x) for x in gb],'equivalent_condition':'M² proportional to I2; equivalently M scalar or trace(M)=0','cases':results,'residual_factor_types':factors}
 Path(__file__).with_name('exterior4_self_reflection_results.json').write_text(json.dumps(data,indent=2))
 print('ALL EXTERIOR SELF-REFLECTION CLASSIFICATION CHECKS PASSED',flush=True)

if __name__=='__main__':main()
