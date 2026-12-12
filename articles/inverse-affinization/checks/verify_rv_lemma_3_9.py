"""Audit the corrected constant identities of RV v2 Lemma 3.9.

All closed matching-orbit types are checked; no use of RV completeness.
The printed lambda-lambda^2 in (3.18) is compared with the corrected
lambda-lambda^{-1}. The PDF page was independently rendered and inspected.
"""
import sympy as s
import json
from oneway_components import T,q
lam=s.symbols('lambda',nonzero=True);delta=lam-1/lam;w=q-1/q
blocks=[
 ('pair',s.Matrix([[0,1],[1,delta]]),s.zeros(2)),
 ('two_pairs',s.Matrix([[0,0,0,1],[0,0,1,0],[0,1,delta,0],[1,0,0,delta]]),s.zeros(4)),
 ('prefix_pair',s.Matrix([[0,0,0],[0,0,1],[0,1,delta]]),s.diag(1,0,0)),
 ('middle_pair',s.Matrix([[0,0,1],[0,lam,0],[1,0,delta]]),s.zeros(3)),
 ('prefix_middle',s.diag(0,lam),s.diag(1,0)),
 ('two_prefix',s.zeros(2),s.eye(2)),
 ('two_middle',s.eye(2)*lam,s.zeros(2))]
results={}
for name,G,Q in blocks:
 n=G.rows;t=T(n);g=s.kronecker_product(s.eye(n),G);p=s.kronecker_product(s.eye(n),Q)
 tests={
 '3.16_or_3.17':(G-lam*s.eye(n))*(G+s.eye(n)/lam)*(G if Q!=s.zeros(n) else s.eye(n)),
 '3.18_idempotence':Q*Q-Q,'3.18_left_annihilation':G*Q,'3.18_right_annihilation':Q*G,
 '3.18_correct_polynomial':Q-s.eye(n)-delta*G+G*G,
 '3.19':t*g*t*g-g*t*g*t,
 '3.20':t*g*t*p-p*t*g*t,
 '3.21':t*p*t*p-p*t*p*t-w*(t*p-p*t),
 '3.22':t*p*t*g-g*t*p*t-w*(p*t*g-g*t*p)
 }
 for label,e in tests.items():assert all(s.cancel(z)==0 for z in e),(name,label)
 results[name]=list(tests)
G=s.Matrix([[0,0,0],[0,0,1],[0,1,delta]]);Q=s.diag(1,0,0)
wrong=Q-s.eye(3)-(lam-lam**2)*G+G*G
assert s.cancel(wrong[1,2]-(lam**2-1/lam))==0
out={'status':'PASS','identities':'RV v2 Lemma 3.9, correcting the coefficient in (3.18)',
 'all_closed_blocks':results,'literal_3_18_discrepancy_entry':str(s.factor(wrong[1,2])),
 'expected_correct_coefficient':'lambda-lambda^{-1}',
 'note':'The printed repetition GQ=GQ is read as the intended two identities GQ=QG=0; both are checked.'}
print(json.dumps(out,indent=2))
