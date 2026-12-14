"""Fixed finite-group witnesses, full braid catalogue and pair audits."""
from __future__ import annotations
import argparse,csv
from collections import defaultdict
from functools import lru_cache
from itertools import combinations,product
from .database import DB, read_lines, write_lines, SELECT, save, ROOT
from .find_quandles import collisions, primes, permutations_for
from .colour import from_group, quandle, inverse, generated, conj, relations, plan
from .links import coordinates, subbraid, bell_trace

# 0-based permutations. Each list gives the images, not the cycle notation.
WITNESSES=(
    ('PGL',13,(0,1,6,4,9,10,3,2,12,13,11,8,7,5)),
    ('S',7,(0,1,2,4,5,6,3)),
    ('S',6,(0,2,1,4,5,3)),
    ('PGL',11,(0,1,5,7,6,9,8,10,3,4,11,2))
)
GROUPS=['PGL13','S7','S6','PGL11']


@lru_cache(None)
def tables():
    out={}
    for family,n,root in WITNESSES:
        gens=permutations_for(family,n)
        G=generated(gens)
        inverse_witness=next(g for g in sorted(G) if conj(g,root)==inverse(root))
        name=family+str(n)
        t=from_group(name,gens,root,G)
        t.meta['inverse_witness']=inverse_witness
        out[name]=t
    assert [out[k].q for k in GROUPS]==[182,210,120,132]
    return out


def evaluate(n, word, check=False):
    """I_647. Distinct quandles cross by ordinary flip. Only Bell with
    any other block has mixed monodromy -1. The filler has one colour.
    """
    _,lk=coordinates(n,word)
    m=len(lk)
    t=tables()
    @lru_cache(None)
    def v(k,mask):
        if mask==0:
            return (1,0) if k==0 else 1
        s,w=subbraid(n,word,mask)
        if k==0:
            return bell_trace(s,w)
        g=t[GROUPS[k-1]]
        result=g.count(s,w)
        if check and g.q**(s-1)<=900000:
            assert result==g.direct(s,w)
        return result
    total=[0,0]
    for a in product(range(6),repeat=m):
        masks=[0]*6
        for j,c in enumerate(a): masks[c]|=1<<j
        sign=sum(lk[i][j] for i in range(m) for j in range(m)
                 if not a[i] and a[j])
        coeff=(-1)**(sign%2)
        for k in range(1,5):
            coeff*=v(k,masks[k])
        b=v(0,masks[0])
        total[0]+=coeff*b[0]
        total[1]+=coeff*b[1]
    data={key:v(i+1,(1<<m)-1) for i,key in enumerate(GROUPS)}
    if m==1:
        assert total[0]==1+sum(data.values())
    return dict(I647=total,**data)


def cover_verification(data, catalog):
    """Exact minimum sum of degrees of a separating vector within this
    catalogue. The winning vector is verified also as an unweighted sum.
    """
    pairs=collisions(data)
    masks=[]
    for k in catalog:
        wins=[i for i,(a,b) in enumerate(pairs) if k['counts'][a]!=k['counts'][b]]
        assert wins==k['win_indices']
        masks.append(sum(1<<i for i in wins))
    choices=[[i for i,b in enumerate(masks) if b&(1<<j)] for j in range(len(pairs))]
    order=sorted(range(len(pairs)),key=lambda j:len(choices[j]))
    @lru_cache(None)
    def solve(mask):
        if mask==0:return (0,())
        j=next(j for j in order if mask&(1<<j))
        answers=[]
        for i in choices[j]:
            c,tail=solve(mask&~masks[i])
            answers.append((c+catalog[i]['degree'],(i,)+tail))
        return min(answers)
    c,answer=solve((1<<len(pairs))-1)
    used=[next(i for i,v in enumerate(catalog) if tuple(v['root'])==root
          and v['group']==family+str(n)) for family,n,root in WITNESSES]
    assert c==sum(catalog[i]['degree'] for i in used)==644
    assert all(sum(catalog[i]['counts'][a]-catalog[i]['counts'][b] for i in used)
               for a,b in pairs)
    return dict(entries=len(catalog),pair_count=len(pairs),min_degree=c,
                one_optimum=answer,chosen=used,states=solve.cache_info().currsize)


def run(records, old, selected=False):
    for i,row in enumerate(records):
        name=row['name']
        if selected and name not in SELECT:continue
        if i%250==0:
            print('647',i, name,flush=True)
        n,w=row['n'],row['word']
        data=evaluate(n,w,selected)
        rev=evaluate(n,w[::-1])
        assert data==rev, (name,data,rev)
        if old:
            assert old[name]['word']==w
        yield dict(name=name,reverse_equal=True,**data)


def collisions_summary(records,old,new,write=False):
    K=primes(records)
    data={r['name']:{**r,**old[r['name']],**new[r['name']]} for r in K}
    assert len(data)==2977
    summary={}
    fields=['I3','PSL','M11','I59','I727','I787',*GROUPS,'I647']
    for test in ['A','J','H','K','AJHK']:
        pairs=collisions(K,test)
        summary[test]=dict(distinct=len({str([r[k] for k in test]) for r in K}),
            pairs=len(pairs),separated={f:sum(data[a][f]!=data[b][f] for a,b in pairs)
            for f in fields})
    summary['distinct']={f:len({str(r[f]) for r in data.values()}) for f in fields}
    summary['joint_647_classical']=len(collisions(list(data.values()),['J','H','K','A','I647']))
    summary['chosen_groups']={key:t.meta for key,t in tables().items()}
    summary['coverage']=cover_verification(K,list(read_lines(DB/'search.jsonl')))
    assert summary['joint_647_classical']==0
    if write:
        pairs=collisions(K)
        catalog=list(read_lines(DB/'search.jsonl'))
        for i,key in zip(summary['coverage']['chosen'],GROUPS):
            assert all(catalog[i]['counts'][name]==data[name][key] for name in catalog[i]['counts'])
        save(DB/'comparison.json',summary)
        with open(DB/'equal_classical_pairs.csv','w',newline='',encoding='utf8') as f:
            out=csv.writer(f)
            out.writerow(['first','second']+[k+' difference' for k in GROUPS]+['I647(first)','I647(second)','integer difference'])
            for a,b in pairs:
                x,y=data[a],data[b]
                assert x['I647'][1]==y['I647'][1]
                out.writerow([a,b]+[x[k]-y[k] for k in GROUPS]+
                     [render(x['I647']),render(y['I647']),x['I647'][0]-y['I647'][0]])
        with open(DB/'values.csv','w',newline='',encoding='utf8') as f:
            out=csv.writer(f)
            out.writerow(['name','strands','word',*fields])
            for r in records:
                v=old[r['name']]|new[r['name']]
                out.writerow([r['name'],r['n'],' '.join(map(str,r['word']))]+
                             [render(v[k]) if k.startswith('I') else v[k] for k in fields])
    return summary


def render(pair):
    a,b=pair
    if not b:return str(a)
    term=('' if abs(b)==1 else str(abs(b))+'*')+'sqrt(2)'
    return (str(a) if a else '')+('+' if b>0 and a else '-' if b<0 else '')+term


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--selected',action='store_true')
    ap.add_argument('--summarize',action='store_true')
    opts=ap.parse_args()
    prefix='selected_' if opts.selected else ''
    rows=list(read_lines(DB/(prefix+'classical.jsonl')))
    old={k['name']:k for k in read_lines(DB/(prefix+'values.jsonl'))}
    target=DB/(prefix+'values647.jsonl')
    if not opts.summarize:
        write_lines(target,run(rows,old,opts.selected))
    new={k['name']:k for k in read_lines(target)}
    if opts.selected:
        print('Selected',len(new),new['11n_34'],new['11n_42'])
    else:
        print(collisions_summary(rows,old,new,True)['AJHK'])


if __name__=='__main__':
    main()

