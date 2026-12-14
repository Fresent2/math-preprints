"""Uniform edge certificates using Ward factorization and the closed mu formula.
The two-body theorem makes each pair difference affine in the charged grade d.
For different neutral partitions with equal early labels, use the odd-in-gamma
part of the charged second coefficient, since the universal neutral remainder
is even and the normalized weight-four primary matrix is I+24 j u^2 I.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from functools import lru_cache
from charged_pairwise import Pairwise
from edge9_certificate import patterns, normalized_moments
from neutral_schur import partitions,kappa,tau,content
from time import time
import argparse,json
G=F(1,1009)

def grade(w):return sum(r for r,t in w)
@lru_cache(None)
def label(p):
    j=sum(p);co=content(p)
    return kappa(p),tau(p),5*sum(c**3 for c in co)+(6*j+1)*sum(co) # 8 mu

def word(R,d,sign):
    assert d>=grade(R)
    return tuple(sorted(tuple((r,t if sign==1 else 2-t) for r,t in R)+((1,0 if sign==1 else 2),)*(d-grade(R))))

def affine_test(v0,v1,d0):
    slope=v1-v0
    if not slope:return bool(v0),None if v0 else 'identical'
    root=d0-v0/slope
    return root.denominator!=1 or root<d0, str(root)

def run(N=16):
    failures=[];reports=[];exception_certificates=[]
    # Verify the neutral-only label uniqueness independently at every j<=N.
    for j in range(N+1):
        ps=partitions(j)
        if len({label(p) for p in ps})!=len(ps):
            print('neutral-only labels collide at j',j,'stop',flush=True);return False
    for sign in (1,-1):
        plus=Pairwise(G);minus=Pairwise(-G);charged_records={}
        for b in range(N+1):
            start=time();gs=defaultdict(list);patterns_b=patterns(b)
            for w in patterns_b:gs[normalized_moments(w)].append(w)
            ch_pairs=0;bad=[]
            for ws in gs.values():
                for a,z in combinations(ws,2):
                    d0=max(b,grade(a),grade(z))
                    dif=lambda d:plus.value(word(a,d,sign))-plus.value(word(z,d,sign))
                    v0,v1=dif(d0),dif(d0+1)
                    ok,root=affine_test(v0,v1,d0);ch_pairs+=1
                    if not ok:bad.append(('charged',a,z,d0,str(v0),str(v1),root))
            charged_records[b]=not bad
            # Positive neutral labels. All different (C,S) classes are distinguished
            # generically by gamma unless the formal labels coincide.
            lab_count=0;mixed_pairs=0;same_pairs=0
            for j in range(1,b+1):
                groups=defaultdict(list)
                for w in patterns(b-j):
                    C,S=normalized_moments(w)
                    for p in partitions(j):
                        K,T,M=label(p);groups[(K,sign*S,4*C+27*T,M)].append((w,p));lab_count+=1
                for ws in groups.values():
                    for (a,p),(z,t) in combinations(ws,2):
                        if p==t:
                            same_pairs+=1
                            assert normalized_moments(a)==normalized_moments(z)
                            if not charged_records[b-j]:bad.append(('inherited charged failure',j,a,z))
                            continue
                        mixed_pairs+=1
                        # The difference of the two e polynomials is affine in d.
                        # Its odd evaluation at +/- G is also affine in d.
                        d0=max(b-j,grade(a),grade(z))
                        def diff(d):
                            x=word(a,d,sign);y=word(z,d,sign)
                            return plus.value(x)-plus.value(y)-minus.value(x)+minus.value(y)
                        v0,v1=diff(d0),diff(d0+1)
                        ok,root=affine_test(v0,v1,d0)
                        if not ok:
                            # A single integral zero of the affine odd test can be
                            # certified by the exact universal Ward jet, rather than
                            # constructing the large affine block at that grade.
                            if root not in (None,'identical'):
                                dd=int(F(root));assert F(root)==dd and dd>=d0
                                from ward_neutral_jet import universal_mixed
                                res=universal_mixed(dd,j,a,p,z,t,sign)
                                exception_certificates.append(dict(sign=sign,defect=b,charged_grade=dd,neutral_grade=j,patterns=[a,z],partitions=[p,t],residue=res,prime=1000033))
                                if res:continue
                            bad.append(('mixed',j,a,p,z,t,d0,str(v0),str(v1),root))
            rec=dict(sign=sign,defect=b,charged_patterns=len(patterns_b),charged_pairs=ch_pairs,positive_neutral_labels=lab_count,same_partition_pairs=same_pairs,mixed_pairs=mixed_pairs,failures=len(bad))
            reports.append(rec)
            print(rec,'seconds',round(time()-start,2),flush=True)
            if bad:
                print('FAILURES',bad[:10],flush=True);failures.extend(bad)
                # continue exploration
    return reports,failures,exception_certificates

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('N',type=int,default=16);p.add_argument('--json',default='ward_edge_certificate.json');a=p.parse_args()
    result=run(a.N)
    if result is False:raise SystemExit(1)
    reports,failures,exception_certificates=result
    from pathlib import Path
    Path(a.json).write_text(json.dumps(dict(reports=reports,failures=failures,exception_certificates=exception_certificates),indent=2))
    if failures:raise SystemExit(2)
    print('PASS uniform full-block edge certificate through',a.N,flush=True)
