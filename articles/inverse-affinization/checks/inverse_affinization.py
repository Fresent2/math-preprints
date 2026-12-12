"""Constructive, certified inverse affinization for the one-way sector.

The input is a SymPy matrix of rational functions in u with exact constants.
The output records every allowed transformation, a finite alpha, and a constant
idempotent A. It verifies the resulting identity and constant reflection
equation. No assumption of regularity at u=1 is used.
"""
from dataclasses import dataclass
import sympy as s
from reflection_braided import gauge,cyclic,constant_residual,is_zero

def clean(M):return M.applyfunc(s.cancel)
def equal(a,b):return s.cancel(a-b)==0

@dataclass
class InverseResult:
    alpha: object
    A: s.Matrix
    representative: s.Matrix
    transformations: list
    original: s.Matrix

    def json(self):
        return {'alpha':str(self.alpha),
                'constant_idempotent':[[str(x) for x in row] for row in self.A.tolist()],
                'rank':self.A.rank(),
                'transformations':[
                    {'operation':k,'value':str(v)} for k,v in self.transformations],
                'verified_constant_RE':True,'verified_reconstruction':True}

def reconstruct(K,u,q=None):
    q=s.Symbol('q',nonzero=True) if q is None else q
    K=clean(s.Matrix(K));original=K.copy();n=K.rows
    if n!=K.cols or n<2:raise ValueError('Expected a square matrix of dimension >=2')
    if any(not equal(K[i,j]*K[j,i],0) for i in range(n) for j in range(i+1,n)):
        raise ValueError('The input has a two-way pair; use the other classification branch.')
    for i in range(n):
        if sum(not equal(K[i,j],0) for j in range(n) if j!=i)>1:
            raise ValueError('Off-diagonal row sparsity fails.')
        if sum(not equal(K[j,i],0) for j in range(n) if j!=i)>1:
            raise ValueError('Off-diagonal column sparsity fails.')
    edges=[(i,j) for i in range(n) for j in range(n) if i!=j and not equal(K[i,j],0)]
    src={j for i,j in edges};dst={i for i,j in edges}
    if src & dst:raise ValueError('The off-diagonal support is not a one-way matching.')
    if any(equal(K[i,i],0) for i in range(n)):
        raise ValueError('This inverse routine requires the invertible one-way sector.')
    steps=[]
    def scale(f):
        nonlocal K
        f=s.cancel(f);K=clean(f*K);steps.append(('scalar',f))
    def rotate(k):
        nonlocal K
        K=gauge(K,u,k);steps.append(('cyclic_gauge',k))
    scale(1/K[0,0])
    def intervals():
        blocks=[]
        start=0
        for i in range(1,n+1):
            if i==n or not equal(K[i,i],K[start,start]):
                blocks.append((start,i,K[start,start]));start=i
        return blocks
    blocks=intervals()
    if len(blocks)>3:raise ValueError('More than three consecutive diagonal types.')
    if len(blocks)==3:
        tail=blocks[-1]
        if not equal(tail[2],u**-2):
            raise ValueError('The third diagonal type is not u^(-2).')
        rotate(n-tail[0])
        blocks=intervals()
    if len(blocks)==2:
        m=blocks[0][1]
        if not equal(blocks[0][2],1):raise ValueError('Unexpected first diagonal normalization.')
        r=s.cancel(1/blocks[1][2])
        alpha=s.cancel((r/u-u)/(r-1))
        if u in alpha.free_symbols:
            raise ValueError('The diagonal ratio has no constant Mobius parameter.')
        if not equal(blocks[1][2],(alpha-1/u)/(alpha-u)):
            raise ValueError('Diagonal ratio reconstruction failed.')
        if equal(alpha,0):
            rotate(n-m)
        else:
            A=clean((alpha-u)/(u-1/u)*(K-s.eye(n)))
            return finish(original,K,A,alpha,steps,u,q)
    blocks=intervals()
    if len(blocks)!=1 or not equal(blocks[0][2],1):
        raise ValueError('Failed to reduce to equal diagonals.')
    Q=clean((K-s.eye(n))/(u-1/u))
    if any(u in x.free_symbols for x in Q):
        raise ValueError('The equal-diagonal off-diagonal dependence is incorrect.')
    if is_zero(Q):
        return finish(original,K,s.zeros(n),s.Integer(0),steps,u,q)
    edges=[(i+1,j+1) for i in range(n) for j in range(n) if i!=j and Q[i,j]!=0]
    ordered=sorted(edges,key=lambda e:e[1])
    if any(ordered[i][0]<=ordered[i+1][0] for i in range(len(ordered)-1)):
        raise ValueError('The target map is not strictly decreasing.')
    b=max(min(i,j) for i,j in edges)
    upper=min(max(i,j) for i,j in edges)
    if b>=upper:raise ValueError('The matching has no common cut.')
    D=s.diag(*([1]*b+[0]*(n-b)))
    S=cyclic(n,s.Integer(1))**b
    A=clean(S*(D-Q)*S.T)
    rotate(n-b)
    scale(u**-2)
    return finish(original,K,A,s.Integer(0),steps,u,q)

def finish(original,K,A,alpha,steps,u,q):
    if any(u in x.free_symbols for x in A):raise ValueError('Extracted matrix is not constant.')
    if not is_zero(A*A-A):raise ValueError('Extracted matrix is not idempotent.')
    if not is_zero(constant_residual(A,q)):raise ValueError('Constant reflection equation failed.')
    want=s.eye(A.rows)+(u-1/u)/(alpha-u)*A
    if not is_zero(K-want):raise ValueError('Reconstruction identity failed.')
    rebuilt=original.copy()
    for op,arg in steps:
        rebuilt=clean(arg*rebuilt) if op=='scalar' else gauge(rebuilt,u,arg)
    if not is_zero(rebuilt-K):raise ValueError('Recorded gauge sequence failed.')
    return InverseResult(alpha,A,K,steps,original)

def demo():
    import json
    from pathlib import Path
    u=s.Symbol('u');a=s.Symbol('alpha',nonzero=True)
    H=s.diag(0,0,1,1);H[2,0]=H[1,3]=1
    Q=H-s.diag(0,0,1,1)
    I=s.eye(4)
    tests={
        'finite_crossing':I+(u-1/u)/(a-u)*H,
        'alpha_plus_one':I+(u-1/u)/(1-u)*H,
        'alpha_minus_one':I+(u-1/u)/(-1-u)*H,
        'zero_parameter':I-(u-1/u)/u*H,
        'unipotent':I+(u-1/u)*Q,
        'three_diagonal_types':gauge(I+(u-1/u)/(a-u)*H,u,1),
        'scalar_matrix':(u*u+1)/(u-3)*I,
    }
    # Arbitrary allowed word, including sign and a nonconstant common scalar.
    D=s.diag(2,3,5,7)
    tests['composite_gauge_word']=clean((u+2)/(u*u+3)*D.inv()*gauge(tests['finite_crossing'].subs(u,-u),u,3)*D)
    out={}
    for name,K in tests.items():
        out[name]=reconstruct(K,u).json()
    # The algorithm must reject a common-cut idempotent with increasing map.
    bad=s.diag(0,0,1,1);bad[2,0]=bad[3,1]=1
    try:
        reconstruct(I+(u-1/u)/(2-u)*bad,u)
    except ValueError as exc:
        out['negative_control_rejected']=str(exc)
    else:
        raise AssertionError('A bad constant reflector was accepted.')
    Path('inverse_affinization_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':demo()
