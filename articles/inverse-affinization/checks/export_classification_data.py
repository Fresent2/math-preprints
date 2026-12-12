#!/usr/bin/env python3
"""Export explicit finite support/orbit representatives for N=2,...,8.

Arrow tuples are (target, source), matching E_target,source.  Continuous
parameters remain symbolic; generic and exceptional fibers are kept separate.
This output is an executable finite catalogue, not a search over all rational
matrix functions. The manuscript supplies the general necessity theorem.
"""
from itertools import combinations
from math import comb
from pathlib import Path
import json

def tr(edges):return tuple(sorted((b,a) for a,b in edges))
def rotate(n,edges,k):
    f=lambda i:1+(i+k-1)%n
    return tuple(sorted((f(a),f(b)) for a,b in edges))
def crossing(edges):
    chords=[sorted(e) for e in edges]
    return any(a<c<b<d or c<a<d<b
       for z,(a,b) in enumerate(chords) for c,d in chords[z+1:])
def decreasing_supports(n,r):
    for src in combinations(range(1,n+1),r):
        rest=[i for i in range(1,n+1) if i not in src]
        for dst in combinations(rest,r):
            yield tuple(sorted(zip(dst[::-1],src)))
def cut_data(n,r):
    for e in decreasing_supports(n,r):
        if e:
            lo=max(min(a,b) for a,b in e)
            hi=min(max(a,b) for a,b in e)
            cuts=range(lo,hi)
        else:cuts=range(1,n)
        for m in cuts:yield m,e
def complementary(n,data):
    m,e=data
    return n-m,rotate(n,e,n-m)
def transpose_data(data):return data[0],tr(data[1])
def finite_reps(data,actions):
    data=set(data);unseen=set(data);reps=[]
    while unseen:
        seed=min(unseen);orbit={seed};queue=[seed]
        while queue:
            x=queue.pop()
            for fun in actions:
                y=fun(x);assert y in data
                if y not in orbit:orbit.add(y);queue.append(y)
        unseen.difference_update(orbit);reps.append(min(orbit))
    return sorted(reps)
def record(edges,m=None):
    r={'arrows_target_source':edges,'rank_Q':len(edges),
       'cyclic_crossing':crossing(edges)}
    if m is not None:r['cut_m']=m
    return r
def singular_supports(n,r):
    for src in combinations(range(1,n+1),r):
        rest=[i for i in range(1,n+1) if i not in src]
        for dst in combinations(rest,r):
            for phase in range(r):
                yield tuple(sorted((dst[(phase-i)%r],j) for i,j in enumerate(src)))
def singular_count(n,r):
    count=comb(n,r)*comb(n-r,r)
    if n%2==0:
        count+=2**r*comb(n//2,r)
        if r%2==0:count+=comb(n//2,r//2)*comb((n-r)//2,r//2)
    assert (r*count)%(2*n)==0
    return r*count//(2*n)

def main():
    output={};summary={}
    for n in range(2,9):
        U=[];G=[];S=[];J=[]
        for r in range(0,n//2+1):
            data=set(cut_data(n,r))
            generic=finite_reps(data,[transpose_data])
            special=finite_reps(data,[transpose_data,lambda x:complementary(n,x)])
            G.extend(record(e,m) for m,e in generic)
            S.extend(record(e,m) for m,e in special)
            assert len(generic)==(n-1 if r==0 else comb(2*r,r)*comb(n+1,2*r+1)//2)
            if r:
                unipotent=finite_reps(decreasing_supports(n,r),[tr])
                U.extend(record(e) for e in unipotent)
                assert len(unipotent)==comb(n,r)*comb(n-r,r)//2
                sing=finite_reps(singular_supports(n,r),[tr,lambda e:rotate(n,e,1)])
                assert len(sing)==singular_count(n,r)
                for e in sing:
                    by_source=sorted(e,key=lambda z:z[1]);last=by_source[-1][0]
                    item=record(e)
                    item['spectral_powers_target_source_power']=[(a,b,int(a<last)) for a,b in by_source]
                    constant=[]
                    for k in range(n):
                        z=rotate(n,e,k);order=sorted(z,key=lambda z:z[1])
                        if all(order[i][0]>order[i+1][0] for i in range(r-1)):
                            constant.append(z)
                    assert constant
                    item['constant_decreasing_representative']=min(constant)
                    J.append(item)
        twoway=[{'ell':ell,'pair_count':p,'middle_size':n-ell-2*p,
                 'sigma_present':ell>0,'rho_present':n-ell-2*p>0,
                 'undirected_pairs':[(ell+i,n-i+1) for i in range(1,p+1)]}
                for p in range(1,n//2+1) for ell in range(n-2*p+1)]
        output[n]={'singular':J,'unipotent_nontrivial':U,
          'nonzero_alpha_generic_t':G,'nonzero_alpha_each_t_pm2':S,
          'two_way_normalized_supports_before_D8':twoway}
        summary[n]={k:len(v) for k,v in output[n].items()}
        summary[n]['crossing_certified_omissions']={
           'unipotent':sum(x['cyclic_crossing'] for x in U),
           'generic_t':sum(x['cyclic_crossing'] for x in G),
           'each_special_t':sum(x['cyclic_crossing'] for x in S)}
    payload={'indexing':'1-based; arrows are (target,source)',
       'scalar_class':'I is separate; excluded from the one-way fiber catalogues',
       'generic_t':'t=alpha^2+alpha^-2 outside {-2,2}; choose one alpha lift',
       'special_t':'each of t=2 and t=-2, separately',
       'continuous_parameters':'Do not interpret finite-fiber counts as a finite total quotient.',
       'RV_coverage':'Crossing is a certified omission from the original standard supports; no converse coverage assertion is made here.',
       'summary':summary,'dimensions':output}
    Path('support_classification.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
