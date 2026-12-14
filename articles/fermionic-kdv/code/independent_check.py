"""Independent bosonic mode-action check, plus agreement of extractors and fits."""
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from row_coefficients import parts,matrix,row_jets,differences
import json

@lru_cache(None)
def move(p,r):
    L=sum(p)+abs(r)+2
    occ={(p[i] if i<len(p) else 0)+L-1-i for i in range(L)}
    out=defaultdict(int)
    for a in occ:
        b=a+r
        if b<0 or b in occ:continue
        pp=tuple(x for i,y in enumerate(sorted(occ-{a}|{b},reverse=True)) if (x:=y-(L-1-i))>0)
        assert sum(pp)==sum(p)+r
        out[pp]+=(-1)**sum(min(a,b)<k<max(a,b) for k in occ)
    return dict(out)

def J(p):
    out=defaultdict(int)
    for r in range(1,sum(p)+1):
        for q,a in move(p,-r).items():
            for v,b in move(q,r).items():out[v]+=r*r*a*b
    return {k:v for k,v in out.items() if v}

def run(N=9):
    cnt=0
    for n in range(N+1):
        ps,rows=matrix(n)
        for p,row in zip(ps,rows):assert J(p)=={ps[j]:a for j,a in row}
        cnt+=len(ps);print('oscillator comparison grade',n,'cumulative',cnt,flush=True)
    pol=json.load(open('shifted_polynomials.json'));rows=[row_jets(n,10) for n in range(13)]
    for m in range(11):assert differences([r[m] for r in rows],m+2)==F(pol[str(m)]['coefficients'][0])
    print('PASS independently extracted primitive coefficients, m=0..10')
    for name,prime in [('row_modular_1000003.log',1000003),('row_modular_1000033.log',1000033)]:
        import re
        data={int(a):int(b) for a,b in re.findall(r'^(\d+) (\d+) \[\]$',open(name).read(),re.M)}
        assert data and all(data.values())
        for m in range(11):
            a=F(pol[str(m)]['coefficients'][0]);assert a.numerator*pow(a.denominator,-1,prime)%prime==data[m]
        print('PASS exact/modular agreement',prime,'nonzero orders',min(data),max(data))
if __name__=='__main__':run()
