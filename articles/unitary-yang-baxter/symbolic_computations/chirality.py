"""An exact cyclotomic certificate for the prime-knot mirror benchmark.

We first compute in the integral group ring of roots of unity, then use
one reduction Z[zeta_N] -> F_p. A distinction modulo p proves inequality
over C. An equality modulo p would not prove equality over C.
"""
from __future__ import annotations
from collections import Counter
from functools import lru_cache
from itertools import product
import argparse, csv, math
from .database import DB,read_lines,write_lines,save
from .benchmark import tables,primes,permutations_for,generated,conj,inverse
from .links import coordinates,subbraid,bell_trace
from .ribbon import Ribbon


P=1163962801
GEN=46
N=math.lcm(8,6,7,5,11,13,17)
PAD=5
LONGITUDE=(
    ('PSL',7,(0,2,7,1,3,6,4,5)),
    ('PGL',7,(0,1,4,7,6,2,3,5)),
    ('PGL',7,(1,2,6,0,3,7,5,4)),
    ('PSL',11,(0,1,3,9,11,7,2,4,5,10,6,8)),
    ('PSL',11,(0,2,11,5,7,4,8,6,1,10,3,9)),
    ('PSL',11,(1,2,4,10,11,8,3,5,6,0,7,9)),
    ('PSL',13,(0,4,9,8,11,10,2,6,1,12,13,7,5,3)),
    ('PSL',13,(1,2,12,0,8,4,9,11,13,3,5,10,6,7)),
    ('PSL',17,(0,3,11,14,1,10,15,12,6,5,17,9,8,2,16,4,13,7)),
)


def prime(p):
    return p>1 and all(p%k for k in range(2,math.isqrt(p)+1))


def residue(term):
    """term = list of (exponent, integer multiplicity)."""
    u=pow(GEN,(P-1)//N,P)
    return sum(a*pow(u,k,P) for k,a in term)%P


def one(x=1):
    return {0:x} if x else {}


def mul(a,b):
    r=Counter()
    for i,c in a.items():
        for j,d in b.items():
            r[(i+j)%N]+=c*d
    return {i:c for i,c in r.items() if c}


def check_ring():
    assert prime(P) and prime(1459)
    assert (P-1)%N==0 and P-1==2**4*3**2*5**2*7*11*13*17*19
    assert pow(GEN,P-1,P)==1
    assert all(pow(GEN,(P-1)//k,P)!=1 for k in (2,3,5,7,11,13,17,19))
    assert (residue([(N//8,1),(-N//8,1)])**2-2)%P==0


@lru_cache(None)
def ribbons():
    check_ring()
    out=[]
    for j,(f,p,r) in enumerate(LONGITUDE):
        t=Ribbon(f+str(p)+'_'+str(j),permutations_for(f,p),r)
        assert N%t.r==0
        # The inverse witness may be in PGL and outside PSL. It then
        # implements an automorphism of the ambient PSL group.
        big=generated(permutations_for('PGL',p))
        u=next(k for k in sorted(big) if conj(k,r)==inverse(r)
               and conj(k,t.generator)==inverse(t.generator))
        G=generated(permutations_for(f,p))
        assert all(conj(u,k) in G for k in permutations_for(f,p))
        t.meta['inverse_witness']=u
        out.append(t)
    assert [t.q for t in out]==[24,56,42,132,60,110,84,156,144]
    assert [t.r for t in out]==[7,6,8,5,11,6,13,7,17]
    assert sum(t.q for t in out)+sum(t.q for t in tables().values())+PAD+2==1459
    return out


def components(n,word,check=False):
    B=tuple(tables().values())
    R=ribbons()
    _,lk=coordinates(n,word)
    c=len(lk)
    k=len(B)+len(R)+2
    d={0:[one() for _ in range(k)]}
    for mask in range(1,1<<c):
        a,w=subbraid(n,word,mask)
        x,y=bell_trace(a,w)
        bell=one(x)
        if y:
            bell.update({N//8:y,7*N//8:y})
        terms=[bell,one(PAD**mask.bit_count())]
        counts=[t.count(a,w) for t in B]
        terms.extend(one(v) for v in counts)
        hist=[q.histogram(a,w) for q in R]
        for q,h in zip(R,hist):
            terms.append({j*(N//q.r):v for j,v in enumerate(h) if v})
            if check and q.q**(a-1)<=900000:
                assert q.direct(a,w)==h
        d[mask]=terms
    # The last mask is the full link.
    result=Counter()
    for f in product(range(k),repeat=c):
        masks=[0]*k
        for i,u in enumerate(f):masks[u]|=1<<i
        sign=sum(lk[i][j] for i in range(c) for j in range(c) if not f[i] and f[j])
        term=one(-1 if sign%2 else 1)
        for j,mask in enumerate(masks):
            if mask:term=mul(term,d[mask][j])
        result.update(term)
    rep=sorted((u,v) for u,v in result.items() if v)
    return dict(group_ring=rep,counts=counts,histograms=hist,residue=residue(rep))


def run(rows,check):
    for j,r in enumerate(rows):
        if j%250==0:print('1459',j,r['name'],flush=True)
        n,w=r['n'],r['word']
        a=components(n,w,check)
        b=components(n,[-x for x in w])
        t=components(n,w[::-1])
        assert a==t
        assert b['counts']==a['counts']
        assert b['histograms']==[v[:1]+v[:0:-1] for v in a['histograms']]
        assert b['group_ring']==sorted(((-u)%N,v)for u,v in a['group_ring'])
        yield dict(name=r['name'],**a,mirror_residue=b['residue'],reverse_equal=True)


def report(rows,v):
    labels={q['name']:q.get('symmetry_type','').strip() for q in read_lines(DB/'source.jsonl')}
    names=[k['name'] for k in primes(rows)]
    allowed={'reversible','chiral','negative amphicheiral','positive amphicheiral','fully amphicheiral'}
    book=[]
    missing=0
    for a in names:
        t=labels[a]
        assert t in allowed
        r,s=v[a]['residue'],v[a]['mirror_residue']
        book.append((r,a,0,t))
        if t in {'reversible','chiral'}:
            assert r!=s
            book.append((s,a,1,t))
        else:
            assert r==s
            assert all(h[1:]==h[:0:-1] for h in v[a]['histograms'])
        if v[a]['group_ring']==[]:missing+=1
    book.sort()
    assert len(book)==5876 and len({t[0] for t in book})==5876
    with (DB/'orbits1459.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['residue','name','mirror','source_symmetry','positive_step'])
        prev=None
        for r,a,e,t in book:
            out.writerow([r,a,e,t,'' if prev is None else r-prev])
            prev=r
    blocks=[t.meta for t in ribbons()]
    summary=dict(dimension=1459,prime=P,primitive_root=GEN,conductor=N,
           group_ring_generator=pow(GEN,(P-1)//N,P),filler=PAD,ordinary_degree=644,
           longitude_degree=808,orbits=len(book),distinct=len({x[0] for x in book}),
           mirrors_separated=2899,mirror_equal=78,reverse_equal=2977,
           symmetry=dict(Counter(labels[a] for a in names)),zero_group_rings=missing,
           blocks=blocks)
    save(DB/'comparison1459.json',summary)
    print({k:v for k,v in summary.items() if k!='blocks'})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--selected',action='store_true')
    a=ap.parse_args()
    pre='selected_' if a.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    dst=DB/(pre+'values1459.jsonl')
    for t in ribbons():
        assert t.verify()
    write_lines(dst,run(rows,a.selected))
    if not a.selected:
        report(rows,{r['name']:r for r in read_lines(dst)})


if __name__=='__main__':
    main()
