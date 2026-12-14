"""Construct one raw enhanced scalar on the oriented prime representatives.

The fixed prime example combines four ordinary conjugacy classes, nine
longitude classes, ten orientation-sensitive classes and one Bell plane.
The code proves distinctions by one fixed homomorphism of cyclotomic rings.
"""
from __future__ import annotations
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from .database import DB,read_lines,write_lines,save
from .chirality import (P,GEN,N as BASE,check_ring,prime,one,
                         ribbons,tables,subbraid,coordinates,bell_trace)
from .oriented import make
from .native import histogram
from .find_quandles import primes

N=math.lcm(BASE,9)
ZETA=pow(GEN,(P-1)//N,P)
CODES=('M6','M3','T6','T2','M0','V0','Y0','T0','Y3','E11')
DIM=14347
TYPES={'reversible':(0,1),'chiral':(0,1,2,3),'negative amphicheiral':(0,2),
       'positive amphicheiral':(0,2),'fully amphicheiral':(0,)}
OPS=('id','m','r','rm')
GAPS=['12a_'+str(i) for i in (59,67,292,427,700,779,926,995,1012,1049,1055)]
GAPS+=['12n_180','12n_761']


def rep(h):
    r=len(h)
    assert N%r==0
    return {j*(N//r):v for j,v in enumerate(h) if v}


def add(u,v,c=1):
    for k,x in v.items():
        u[k]=u.get(k,0)+c*x
        if not u[k]:del u[k]
    return u


def mul(u,v):
    out=Counter()
    for i,x in u.items():
        for j,y in v.items():
            out[(i+j)%N]+=x*y
    return dict(out)


def star(u):
    return {(-j)%N:x for j,x in u.items()}


def value(a):
    return sum(c*pow(ZETA,i,P) for i,c in a.items())%P


def bell(x):
    a,b=x
    u=one(a)
    if b:u.update({N//8:b,7*N//8:b})
    return u


def check():
    check_ring()
    assert N==6126120 and not (P-1)%N
    assert pow(ZETA,N,P)==1
    assert all(pow(ZETA,N//p,P)!=1 for p in (2,3,5,7,11,13,17))
    assert prime(DIM)
    assert ((DIM-2)**2-8)%DIM!=0


def restrictions(rows,lib=None):
    """Store the nonempty proper subbraids for the few multi-component links."""
    words=set()
    for row in rows:
        if row['components']<=1:continue
        for mask in range(1,(1<<row['components'])-1):
            n,w=subbraid(row['n'],row['word'],mask)
            words.add((n,tuple(w)))
    out={k:[] for k in words}
    for code in CODES:
        q=make(code)
        for n,w in words:
            h=histogram(q,n,w,lib)
            out[n,w].append(h)
        del q
    return out


def conv(f,g):
    """Convolution on component assignments, with disjoint subsets."""
    h={}
    for a in f:
        h[a]={}
        b=a
        while True:
            add(h[a],mul(f[a^b],g[b]))
            if not b:break
            b=(b-1)&a
    return h


def link(row,fixed,raw,short):
    n,w=row['n'],row['word']
    _,lk=coordinates(n,w)
    allmask=(1<<len(lk))-1
    M=4+9+len(CODES)
    pure=[{0:one()} for _ in range(M)]
    bs={0:one()}
    for mask in range(1,allmask+1):
        m,v=subbraid(n,w,mask)
        bs[mask]=bell(bell_trace(m,v))
        if mask==allmask:
            terms=[one(x) for x in fixed['counts']]+[rep(z)for z in fixed['histograms']]
            terms+=[rep(z[0])for z in raw]
        else:
            terms=[one(q.count(m,v))for q in tables().values()]
            terms+=[rep(q.histogram(m,v)) for q in ribbons()]
            terms+=[rep(z)for z in short[m,tuple(v)]]
        assert len(terms)==M
        for a,g in zip(pure,terms):a[mask]=g
    d=pure[0]
    for a in pure[1:]:d=conv(d,a)
    result={}
    for mask in range(allmask+1):
        sign=sum(lk[i][j]for i in range(len(lk))for j in range(len(lk))
                 if mask>>i&1 and not mask>>j&1)
        add(result,mul(bs[mask],d[allmask^mask]),-1 if sign%2 else 1)
    return result


def combine(row,fixed,raw,short):
    if row['components']>1:
        u=link(row,fixed,raw,short)
        return dict(name=row['name'],direct=sorted(u.items()),residue=value(u))
    a=bell(bell_trace(row['n'],row['word']))
    add(a,one(sum(fixed['counts'])))
    for h in fixed['histograms']:add(a,rep(h))
    assert value(a)==(fixed['residue']-5)%P
    r=a.copy()
    for x,y in raw:
        add(a,rep(x))
        add(r,rep(y))
    vals=list(map(value,[a,star(r),r,star(a)]))
    return dict(name=row['name'],direct=sorted(a.items()),reverse=sorted(r.items()),
                residue=vals[0],values=vals)


def assumptions(x,y,kind):
    # Equalities of integer histograms, stronger than equal residues.
    if kind in ('reversible','fully amphicheiral'):assert x==y
    if kind in ('negative amphicheiral','fully amphicheiral'):
        assert x[1:]==x[:0:-1] and y[1:]==y[:0:-1]
    if kind=='positive amphicheiral':assert x==y[:1]+y[:0:-1]


def report(rows,combined,raw,meta,dst):
    labels={q['name']:q.get('symmetry_type','').strip()for q in read_lines(DB/'source.jsonl')}
    table=primes(rows)
    assert len(table)==2977
    items=[]
    sides=Counter()
    cases=[]
    for row in table:
        name=row['name']
        k=labels[name]
        t=combined[name]['values']
        for j in TYPES[k]:
            items.append((t[j],name,OPS[j],k))
        assert len(set(t))==len(TYPES[k]),(name,t,k)
        for code in CODES:
            a,b=raw[code][name]
            assumptions(a,b,k)
        sides['reverse']+=t[0]!=t[2]
        sides['mirror']+=t[0]!=t[1]
        sides['reverse_mirror']+=t[0]!=t[3]
        if name in GAPS:
            witnesses=[]
            for code in CODES:
                a,b=raw[code][name]
                if value(rep(a))!=value(rep(b)):witnesses.append(code)
            assert witnesses
            cases.append([name,row['n'],' '.join(map(str,row['word'])),t[0],t[2],
                           (t[0]-t[2])%P,' '.join(witnesses)])
    assert len(cases)==13
    assert dict(sides)==dict(reverse=1367,mirror=2946,reverse_mirror=2900)
    items.sort()
    assert len(items)==8562
    pairs=[(a,b)for a,b in zip(items,items[1:])if a[0]==b[0]]
    assert not pairs,pairs[:10]
    with (dst/'oriented_residues.csv').open('w',encoding='utf8',newline='')as f:
        wr=csv.writer(f)
        wr.writerow(['residue','name','operation','symmetry','positive_step'])
        last=None
        for line in items:
            wr.writerow([*line,'' if last is None else line[0]-last])
            last=line[0]
    with (dst/'CDS13.csv').open('w',encoding='utf8',newline='')as f:
        wr=csv.writer(f)
        wr.writerow(['name','strands','word','value','reverse','delta','asymmetric_witnesses'])
        wr.writerows(cases)
    out=dict(modulus=P,primitive_root=GEN,conductor=N,generator=ZETA,
        local_dimension=DIM,total=len(items),distinct=len(set(v[0] for v in items)),
        primary_rows=len(table),asymmetric=list(CODES),degrees=[meta[f]['class_size']for f in CODES],
        separated=dict(sides),partition=dict(Counter(labels[x['name']]for x in table)),
        ordinary_degree=644,longitude_degree=808,
        asymmetric_degree=sum(x['class_size']for x in meta.values()))
    assert out['ordinary_degree']+out['longitude_degree']+out['asymmetric_degree']+2==DIM
    save(dst/'comparison_oriented.json',out)
    print(out)


def main():
    check()
    p=argparse.ArgumentParser()
    p.add_argument('--lib')
    p.add_argument('--out',type=Path,default=DB)
    p.add_argument('--selected',action='store_true')
    p.add_argument('--hist',type=Path,default=DB/'oriented')
    opt=p.parse_args()
    pre='selected_' if opt.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    fixed={x['name']:x for x in read_lines(DB/(pre+'values1459.jsonl'))}
    raw={code:{name:[a,b]for name,a,b in read_lines(opt.hist/(pre+code+'.jsonl'))}for code in CODES}
    meta={code:json.loads((opt.hist/(code+'.json')).read_text(encoding='utf8'))for code in CODES}
    short=restrictions(rows,opt.lib)
    write_lines(opt.out/(pre+'proper_subbraids.jsonl'),([n,w,short[n,w]]for n,w in sorted(short)))
    results=[combine(r,fixed[r['name']],[raw[c][r['name']]for c in CODES],short)for r in rows]
    write_lines(opt.out/(pre+'values_oriented.jsonl'),results)
    if not opt.selected:
        report(rows,{u['name']:u for u in results},raw,meta,opt.out)


if __name__=='__main__':
    main()
