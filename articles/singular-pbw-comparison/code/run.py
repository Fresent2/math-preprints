"""Rebuild the archived mathematical data in a new directory, never overwriting a file."""
import sys
import json
import argparse
from pathlib import Path
from exact import check,write_json,encode,digest
from local import local_case
from artin import exterior_tests
from pbw import Vector
from chains import get_chains
from operator_tests import extra_tests
import series
import normal

ROOT=Path(__file__).resolve().parents[1]
FILES=('local_rings','pbw_comparison','independent','series','normal')
CASES=((5,1),(6,2),(6,1),(7,2),(8,2))
MODELS=((2,1,4),(3,1,4),(4,2,3),(4,1,4),(5,1,3),(6,1,3))

def normalized(x):
    return json.loads(encode(x))

def case_flags(n,p):
    m=n-2*p
    return ['raw','z2']+(['K'] if m else [])+(['theta'] if m==2 else [])

def key(n,p,d):
    return f'n{n}_p{p}_D{d}'

def data(kind,quick=False):
    out={'format':1,'name':kind}
    if kind=='local_rings':
        out.update(field='Q',coordinates='one-based sorted wedge pairs, zero-based monomial positions',
                   spectral_coefficients='R_0=2P, R_1=2I+P-C, R_2=I; all nine coefficients')
        rows={}
        for n,t in CASES[:2] if quick else CASES:
            print(f'  exterior N={n} S{t}',flush=True)
            rows[f'N{n}_S{t}']=local_case(n,t)
        out['charts']=rows
    elif kind=='pbw_comparison':
        out.update(field='Q',letters='(j-1)*n^2 + row*n + col, zero-based row/col',
                   filtration='sum of positive modes; quotient filtration in all three central quotients',
                   meaning='finite row calculations. Stability in m<=3 is provided by the proofs, not extrapolated.',
                   cases=dict(raw='G fixed',z2='G fixed, z2=0',K='G fixed, all K entries zero',
                              theta='G fixed, z2=0, tr K=0'))
        rows={}
        for n,p,d in (MODELS[2:3]+MODELS[4:5] if quick else MODELS):
            print(f'  vector n={n} p={p} D={d}',flush=True)
            obj=Vector(n,p,d)
            rows[key(n,p,d)]=obj.evaluate(case_flags(n,p))
        if quick:
            # Snapshots of the four-dimensional critical example through degree three.
            obj=Vector(4,1,3)
            rows[key(4,1,3)]=obj.evaluate(case_flags(4,1))
        else:
            rows[key(4,1,3)]=Vector(4,1,3).evaluate(case_flags(4,1))
            for c,lo in rows[key(4,1,3)]['cases'].items():
                hi=rows[key(4,1,4)]['cases'][c]
                check(lo['dimensions']==hi['dimensions'][:4])
                check(lo['overlap']==hi['overlap'])
        out['models']=rows
    elif kind=='independent':
        print('  literal exterior paths, lifts and obstructions',flush=True)
        out['artin']=exterior_tests(quick)
        print('  separate path counts and commutative mode counts',flush=True)
        out['paths']=get_chains(quick)
        print('  Weyl differential operators and one-site Schur complements',flush=True)
        out['operators']=extra_tests(quick)
    elif kind=='series':
        out.update(series.certificate(quick))
    elif kind=='normal':
        out.update(normal.certificate(quick))
    else:raise ValueError(kind)
    return normalized(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'recomputed')
    parser.add_argument('--only',choices=FILES,action='append')
    args=parser.parse_args()
    dest=args.out.resolve()
    paths=[dest/(f+'.json') for f in args.only or FILES]
    for p in paths:
        if p.exists():raise FileExistsError(f'choose an empty destination, {p} exists')
    dest.mkdir(exist_ok=True,parents=True)
    for p in paths:
        print(f'Computing {p.stem}',flush=True)
        obj=data(p.stem)
        write_json(p,obj)
        print(f'  written {p.name} canonical SHA-256 {digest(obj)}',flush=True)

if __name__=='__main__':main()

