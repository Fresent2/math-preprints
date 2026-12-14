"""Audit the two census calculations without NumPy, SymPy or any project imports.

Input consists of uncombined integer colour histograms and the Bell sign.
Compare in an actual integral basis of Z[zeta_N] as well as two finite fields.
This checks assembly and separation. To recompute the histograms use oriented.py.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import csv, json, math

BASE = Path(__file__).resolve().parents[1]
K = BASE/'knot_database'
N = 6126120
F = ((2,8), (3,9), (5,5), (7,7), (11,11), (13,13), (17,17))
MOD = [(1163962801,867483233),(1225224000001,293333394985)]
EXTRA = ('M6','M3','T6','T2','M0','V0','Y0','T0','Y3','E11')
ORD = ('PGL13','S7','S6','PGL11')
COPIES = {'chiral':(0,1,2,3),'reversible':(0,1),'negative amphicheiral':(0,2),
          'positive amphicheiral':(0,2),'fully amphicheiral':(0,)}
SIDES = ('id','m','r','rm')


def lines(path):
    with (K/path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def by_name(path):
    out={}
    for row in lines(path+'.jsonl'):
        assert row['name'] not in out
        out[row['name']]=row
    return out


def field_tests():
    assert math.prod(q for p,q in F)==N
    for prime,z in MOD:
        assert all(prime%j for j in range(2,math.isqrt(prime)+1))
        assert pow(z,N,prime)==1
        for p,q in F:
            assert pow(z,N//p,prime)!=1


@lru_cache(maxsize=None)
def basis(k):
    # CRT writes zeta_N^k as a tensor product of prime-power roots.
    # In each factor reduce zeta_q^a by Phi_q, using q=p^e.
    choice=[]
    for p,q in F:
        a=k*pow(N//q,-1,q)%q
        degree=q-q//p
        if a<degree:
            choice.append(((a,1),))
        else:
            choice.append(tuple((a-degree+j*(q//p),-1) for j in range(p-1)))
    return tuple((tuple(item[0] for item in v), math.prod(item[1] for item in v))
                 for v in product(*choice))


def canonical(data):
    z=Counter()
    for exponent,count in data.items():
        for ind,sign in basis(exponent):
            z[ind]+=count*sign
    return tuple(sorted((a,b) for a,b in z.items() if b))


def evaluate(data,prime,z):
    return sum(c*pow(z,j,prime) for j,c in data.items())%prime


def from_hist(counts,bell,hists):
    value=Counter({0:sum(counts)+bell[0],N//8:bell[1],7*N//8:bell[1]})
    for h in hists:
        assert N%len(h)==0 and all(type(n)==int and n>=0 for n in h)
        for j,n in enumerate(h):
            value[j*N//len(h)]+=n
    return {j:c for j,c in value.items() if c}


def rev(d):
    return {(-e)%N:c for e,c in d.items()}


def stored(d):
    return [[e,c]for e,c in sorted(d.items()) if c]


def check_table(path,expected):
    with (K/path).open(encoding='utf-8',newline='') as f:
        prev=None
        rows=list(csv.DictReader(f))
    assert len(rows)==len(expected)
    for r,(score,name,side) in zip(rows,sorted(expected)):
        assert (int(r['residue']),r['name'],r.get('operation',r.get('mirror')))==(score,name,side)
        if prev is not None:
            assert int(r['positive_step'])==score-prev>0
        prev=score


def main(write=False):
    if not __debug__:
        raise RuntimeError('Run Python without -O')
    field_tests()
    labels={a['name']:a['symmetry_type'].strip() for a in lines('source.jsonl')
            if a.get('symmetry_type','').strip()}
    assert len(labels)==2977
    bell=by_name('values')
    ordinary=by_name('values647')
    small=by_name('values1459')
    big=by_name('values_oriented')
    raw=[{k:(a,b) for k,a,b in lines('oriented/'+code+'.jsonl')} for code in EXTRA]
    assert all(set(q)==set(big) for q in [bell,ordinary,small,*raw])
    assert len(big)==2986
    results={}
    for n,tot in ((1459,5876),(14347,8562)):
        integral=set()
        modular=[set()for _ in MOD]
        manifest=[]
        for k,t in labels.items():
            v=small[k]
            B=bell[k]['Bell']
            counts=[ordinary[k][key] for key in ORD]
            assert counts==v['counts']
            h=v['histograms']
            if n==1459:
                a=from_hist(counts+[5],B,h)
                assert v['group_ring']==[[e//3,c] for e,c in stored(a)]
                copies=(0,1) if t in ('reversible','chiral') else (0,)
                data=[a,rev(a)]
                recorded=[v['residue'],v['mirror_residue']]
                assert len({canonical(d) for d in data})==len(copies)
            else:
                a,b=[from_hist(counts,B,h+[q[k][s] for q in raw]) for s in (0,1)]
                assert stored(a)==big[k]['direct'] and stored(b)==big[k]['reverse']
                data=[a,rev(b),b,rev(a)]
                recorded=big[k]['values']
                copies=COPIES[t]
                sig=[canonical(d) for d in data]
                assert len(set(sig))==len(copies)
                assert (sig[0]==sig[1])==(t in ('positive amphicheiral','fully amphicheiral'))
                assert (sig[0]==sig[2])==(t in ('reversible','fully amphicheiral'))
                assert (sig[0]==sig[3])==(t in ('negative amphicheiral','fully amphicheiral'))
            assert [evaluate(d,*MOD[0])for d in data]==recorded
            for i in copies:
                integral.add(canonical(data[i]))
                for bank,(p,z) in zip(modular,MOD):
                    bank.add(evaluate(data[i],p,z))
                manifest.append((recorded[i],k,str(i) if n==1459 else SIDES[i]))
        check_table('orbits1459.csv' if n==1459 else 'oriented_residues.csv',manifest)
        assert len(integral)==len(manifest)==tot
        assert all(len(bank)==tot for bank in modular)
        results[str(n)]=dict(size=tot,integral_distinct=len(integral),
            field_distinct=[len(bank) for bank in modular],
            least_gaps=[min(b-a for a,b in zip(sorted(bank),sorted(bank)[1:])) for bank in modular])
    report=dict(conductor=N,basis_degree=math.prod(q-q//p for p,q in F),maps=MOD,results=results)
    text=json.dumps(report,sort_keys=True,indent=2)
    if write:
        (BASE/'exact_certificates'/'integral_census.json').write_text(text+'\n',encoding='utf8')
    print(text)
    return report


if __name__=='__main__':
    import sys
    main('--write' in sys.argv)

