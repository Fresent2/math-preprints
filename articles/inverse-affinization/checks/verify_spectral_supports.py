"""Every constant cut support through N=8, full exact spectral residual.

This is a finite implementation check. Arbitrary-N completeness is proved in
the manuscript, not inferred from this enumeration.
"""
from itertools import combinations
from pathlib import Path
import json,time
from reflection_sparse import full_residual,to_sympy

def supports(n):
    yield from ((m,{}) for m in range(n+1))
    for r in range(1,n//2+1):
        for sources in combinations(range(n),r):
            rest=[i for i in range(n) if i not in sources]
            for targets0 in combinations(rest,r):
                targets=targets0[::-1]
                pairs=list(zip(sources,targets))
                lo=max(min(a,b) for a,b in pairs)+1
                hi=min(max(a,b) for a,b in pairs)
                for m in range(lo,hi+1):
                    yield m,dict(pairs)

def main():
    start=time.monotonic();out={};total=columns=0
    for n in range(2,9):
        count=0
        for m,arrows in supports(n):
            bad=full_residual(n,m,arrows)
            assert not bad,(n,m,arrows,bad)
            count+=1
        out[n]={'normal_forms':count,'tensor_input_columns':count*n*n,
                'all_residuals_zero':True}
        total+=count;columns+=count*n*n
        print('N',n,'supports',count,'columns',count*n*n,flush=True)
    # Increasing map is still an idempotent across the same cut, but fails RE.
    bad=full_residual(4,2,{0:2,1:3})
    assert bad
    # Independent dense-engine comparison for positive and negative controls.
    import sympy as s
    from reflection_braided import residual
    from reflection_unbraided import residual as original
    q,u,v,a=s.symbols('q u v alpha')
    comparisons=0
    for n,m,arrows in [(3,1,{0:2}),(4,2,{0:2,3:1}),(4,2,{0:2,1:3})]:
        A=s.diag(*([0]*m+[1]*(n-m)))
        for src,dst in arrows.items():A[dst,src]=1
        Ku=u*(a-u)*s.eye(n)+(u*u-1)*A
        Kv=Ku.subs(u,v)
        D=residual(Ku,Kv,q,u,v)
        U=original(Ku,Kv,q,u,v)
        assert all(s.expand(x)==0 for x in D-U)
        R=full_residual(n,m,arrows)
        for i in range(n):
            for j in range(n):
                col=R.get((i,j),{})
                for k in range(n):
                    for l in range(n):
                        expect=to_sympy(col.get((k,l),{}),q,u,v,a)
                        assert s.expand(D[n*k+l,n*i+j]-expect)==0
                        comparisons+=1
    result={'dimensions':out,'total_normal_forms':total,
            'tensor_input_columns':columns,
            'coefficient_domain':'Z[q^+-1,u^+-1,v^+-1,alpha]',
            'all_finite_alpha_included':True,
            'negative_increasing_support_nonzero_columns':len(bad),
            'independent_dense_comparison_entries':comparisons,
            'seconds':time.monotonic()-start}
    Path('spectral_supports.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
