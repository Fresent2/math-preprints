"""Full-block edge test, with explicit neutral quartic coefficient.
The proof uses equal earlier symbolic labels and affine difference in charged
occupation of the zero-deficit mode. Each failed rational specialization
is retried without requiring a uniform choice of gamma across all grades.
"""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from time import time
from neutral_schur import partitions,content
from quartic_certificate import candidate
from ward_edge_certificate import label,word,grade
from edge9_certificate import patterns,normalized_moments
from charged_pairwise import Pairwise
from shifted_second_order import moments
import argparse,json
G=(F(1,1009),F(1,2),F(1,3),F(2,3),F(1,7))
@lru_cache(None)
def calc(g):return Pairwise(g)
@lru_cache(None)
def base(p):return candidate(p),sum(c*c for c in content(p))
@lru_cache(maxsize=20000)
def val(w,g):return calc(g).value(w)
def coeff(R,p,d,sign,g):
    w=word(R,d,sign);C,S=moments(w);j=sum(p);Z,T=base(p)
    return val(w,g)+24*j*F(2,3)*(C+g*S)+Z-g*g*T
    # terms 4 gamma^4 j - gamma^2 j^2 cancel in any comparison

def test(a,p,z,t,d0,sign):
    def diff(d,g):return coeff(a,p,d,sign,g)-coeff(z,t,d,sign,g)
    for g in G:
        x,y=diff(d0,g),diff(d0+1,g);s=y-x
        if x==s==0:continue
        if s==0:return True,None,str(g)
        root=F(d0)-x/s
        if root.denominator!=1 or root<d0:return True,str(root),str(g)
        if any(diff(int(root),g1) for g1 in G if g1!=g):return True,str(root),str(g)
        return False,str(root),str(g)
    return False,'identically zero at tested shifts',None

def run(N=24):
    records=[];failures=[]
    for b in range(N+1):
        for sign in (1,-1):
            start=time();count=0;pairs=0;mix=0;bad=[]
            for j in range(b+1):
                gs=defaultdict(list)
                for w in patterns(b-j):
                    C,S=normalized_moments(w)
                    for p in partitions(j):
                        K,T,M=label(p);gs[(K,sign*S,4*C+27*T,M)].append((w,p));count+=1
                for ws in gs.values():
                    for (a,p),(z,t) in combinations(ws,2):
                        d0=max(b-j,grade(a),grade(z));ok,root,g=test(a,p,z,t,d0,sign)
                        pairs+=1;mix+=p!=t
                        if not ok:bad.append((j,a,p,z,t,d0,root,g))
            row=dict(defect=b,sign=sign,labels=count,pairs=pairs,mixed=mix,failures=len(bad));records.append(row);failures.extend(bad)
            print(row,'seconds',round(time()-start,2),flush=True)
            if bad:print('FAILURES',bad[:20],flush=True)
        if failures:break
    return records,failures
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('N',type=int,default=24);ap.add_argument('--json',default='quartic_edge.json');args=ap.parse_args()
    records,failures=run(args.N)
    from pathlib import Path
    Path(args.json).write_text(json.dumps(dict(records=records,failures=failures),indent=2))
    if failures:raise SystemExit(2)
    print('PASS full-block through defect',args.N,flush=True)
