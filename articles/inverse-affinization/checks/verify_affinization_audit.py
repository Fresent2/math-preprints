"""Exact independent checks for the common-cut inverse affinization lemma.
Run with Python 3 and SymPy. No floating point sampling is used.
"""
from itertools import combinations
from pathlib import Path
import json
import sympy as s
from affinization_audit_compute import Tmat

u,v,q,alpha=s.symbols('u v q alpha', nonzero=True)
omega=q-1/q
h=lambda z:z-1/z

# All decreasing disjoint matchings through N=8; combinatorial identities are
# tested exactly for every possible cut, including arbitrary inactive vertices.
counts={}; total_cuts=0
for n in range(2,9):
 count=0
 for r in range(1,n//2+1):
  for sources in combinations(range(1,n+1),r):
   remaining=tuple(i for i in range(1,n+1) if i not in sources)
   for selected in combinations(remaining,r):
    targets=selected[::-1]
    edges=tuple(zip(targets,sources))
    lo=max(min(a,b) for a,b in edges)
    hi=min(max(a,b) for a,b in edges)
    assert lo<hi
    for cut in range(lo,hi):
     assert all((a<=cut)+(b<=cut)==1 for a,b in edges)
     rotate=lambda i:(i-cut-1)%n+1
     transformed=sorted(((rotate(a),rotate(b)) for a,b in edges),key=lambda x:x[1])
     assert all(transformed[j][0]>transformed[j+1][0] for j in range(r-1))
     assert all((a>n-cut)+(b>n-cut)==1 for a,b in transformed)
     total_cuts+=1
    count+=1
 counts[n]=count

# A weighted N=7 example with a gap in the active endpoints and projector rank
# larger than the off-diagonal rank. This checks more than the displayed RV
# counterexample family Q_{N,r}.
n=7; cut=4
c1,c2,c3=s.symbols('c1 c2 c3')
Q=s.zeros(n);Q[5,0]=c1;Q[3,4]=c2;Q[1,6]=c3
D=s.diag(*([1]*cut+[0]*(n-cut)))
Z=s.zeros(n)
for i in range(n-1):Z[i,i+1]=1
Z[n-1,0]=u
S=Z.subs(u,1)**cut
H=S*(D-Q)*S.T
I=s.eye(n)
assert Q*Q==s.zeros(n)
assert H*H==H
assert s.trace(H)==cut
V=I-h(u)/u*H
G=(Z.subs(u,1/u).inv()**cut)*V*(Z**cut)
assert all(s.factor(x)==0 for x in G-(I+h(u)*Q))
T=Tmat(n);M=s.kronecker_product(I,H)
C=T*M*T*M-M*T*M*T
assert all(s.factor(x)==0 for x in C)

# Scalar cancellation is checked with alpha unconstrained, hence includes all
# finite parameter values after rational interpretation.
x=u/v;y=u*v
scalar=s.factor(y*(1-x)+(y-x)*(alpha-v)/h(v)+(1-x*y)*(alpha-u)/h(u))
assert scalar==0
# Algebraic unitarity: f(u)+f(1/u)+f(u)f(1/u)=0.
f=lambda z:h(z)/(alpha-z)
assert s.factor(f(u)+f(1/u)+f(u)*f(1/u))==0

result={
 'decreasing_matchings_per_dimension':counts,
 'total_matchings':sum(counts.values()),
 'all_permitted_cuts_checked':total_cuts,
 'weighted_example':{'N':n,'edges_1_based':[[6,1],[4,5],[2,7]],'cut':cut,'projector_rank':cut,'offdiagonal_rank':3,'gauge_identity':True,'idempotency':True,'constant_RE':True},
 'general_parameter_scalar_cancellation':True,
 'general_parameter_unitarity':True,
 'sympy_version':s.__version__,
}
print(json.dumps(result,indent=2))
Path('affinization_audit_verification.json').write_text(json.dumps(result,indent=2)+'\n')
