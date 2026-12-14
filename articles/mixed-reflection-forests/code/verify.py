"""Run from any working directory, without Python optimization.
Default: reconstruct all primary models, rank strata, controls and selected
auxiliary bottom models. See structure_checks.py --audit-bottom for all 148.
--core: full metadata and reduced pencils, selected independent reconstructions.
--quick: all stored pencils, colour solutions, small direct controls.
No snapshots are updated, even after success.
"""
import argparse,hashlib,json,os,platform,sys,time
from fractions import Fraction as Q
from pathlib import Path
import sympy as s
import mpmath
import catalog,check_gt,duality,flagcheck,columns,chain,colours,sanity,direct
from catalog import canonical,load,DATA

ROOT=DATA.parent
if not __debug__:raise RuntimeError('Assertions are required. Disable -O and PYTHONOPTIMIZE.')

def manifest():
    p=ROOT/'SHA256SUMS'
    if not p.exists():
        print('Unsealed tree. Skipping release hashes.',flush=True)
        return
    h=0
    for z in p.read_text(encoding='utf8').splitlines():
        assert z
        a,k=z.split('  ',1)
        f=(ROOT/k).resolve()
        assert f.is_relative_to(ROOT)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a, k
        h+=1
    print('SHA-256',h,'files passed',flush=True)

def snapshot(key):
    return load(DATA/(key+'.json'))

def same(a,b,key):
    a=canonical(a)
    if a!=b:
        if type(a)==type(b)==dict:
            for k in sorted(a.keys()|b.keys()):
                if k not in a or k not in b or a[k]!=b[k]:
                    raise AssertionError((key,k,str(a.get(k))[:300],str(b.get(k))[:300]))
        raise AssertionError((key,str(a)[:300],str(b)[:300]))

def legacy_polys(g,old):
    v=s.Symbol('v')
    for case in old['snapshot']['known_models']:
        z=g[catalog.name(case)]
        for p,expected in zip(z['pencils'],case['graded'],strict=True):
            assert p['j']==expected['degree']
            a=[s.Poly(f,v,domain=s.QQ).monic() for f in p['nonunit']]
            b=[s.Poly(f,v,domain=s.QQ).monic() for f in expected['smith_monic']]
            assert a==[f for f in b if f.degree()>0]
            assert len(b)==p['dim']-(z['generic_dimension'] if p['j']==len(z['first'])-1 else 0)
        counts={t:sum(j.values()) for t,j in z['roots'].items()}
        want=[s.Poly(f,v,domain=s.QQ).monic() for f in case['ungraded_nonunit_smith_factors']]
        got=[s.Poly(s.prod(v-s.Rational(t) for t,k in counts.items() if k>=i),v).monic()
             for i in range(max(counts.values(),default=0),0,-1)]
        assert got==want

def run(mode):
    t0=time.monotonic()
    def log(*args):
        print(f'{time.monotonic()-t0:8.2f}s',*args,flush=True)
    print('Environment',sys.version.replace('\n',' '),'SymPy',s.__version__,'mpmath',mpmath.__version__,
          platform.system(),platform.release(),mode,flush=True)
    manifest()
    models,grid,flags,old=map(snapshot,['gt','species','flags','legacy'])
    saved=snapshot('rank_certificates')
    expected=snapshot('jump_table')
    assert not grid.keys()&flags.keys()
    legacy_polys(models,old)
    value,ranks=catalog.assemble(models,grid|flags,old,saved)
    same(value,expected,'jump_table')
    same(ranks,saved,'ranks')
    log('All reduced pencils and previous ten graded and ungraded Smith lists MATCH',value['summary'])
    same(colours.run(models),snapshot('colours'),'colours')
    log('All colour equations and rank drops MATCH')
    cases=['4_2_21','4_2_22','4_2_211','4_2_31','5_2_211','5_2_221','5_2_222',
           '6_2_211','6_2_221','6_2_222','6_3_221','6_3_222','8_4_21']
    quick=['4_2_21','4_2_22']
    gts=sorted(models) if mode=='full' else cases if mode=='core' else quick
    for k in gts:
        z=models[k]
        t=sorted(set(z['solutions'])-set(z['roots']),key=Q)
        x=check_gt.analyse(z['N'],z['r'],z['shape'],t)
        same(x,z,'GT '+k)
        log('GT MATCH',k)
    ds=sorted(grid) if mode=='full' else ['4_2_21','4_2_22','4_2_31','5_2_221','6_2_222','6_3_221'] if mode=='core' else quick
    for k in ds:
        z=grid[k]
        x=duality.compute(z['N'],z['r'],z['shape'])
        if 'i' in z:
            x.update(i=sum(b>=1 for b in z['shape']),k=sum(b>=2 for b in z['shape']))
        same(x,z,'species '+k)
        log('Species MATCH',k)
    if mode!='quick':
        for k,z in flags.items():
            same(flagcheck.compute(z['N'],z['r'],z['shape']),z,'columns '+k)
        log('Exterior-column alternative MATCH')
        same(sanity.controls(models),snapshot('controls'),'typed')
        log('Primitive crossings, wrong points, conjugation, determinant twist MATCH')
        same(direct.run(models),snapshot('direct'),'direct')
        log('Full d^2 unknowns, no graded split MATCH')
        same(chain.run(models),snapshot('chain'),'recursion')
        log('Partial trace recurrence and all auxiliary coefficients MATCH')
    else:
        z=models['4_2_22']
        same(chain.chain_record(4,2,[2,2]),snapshot('chain')['4_2_22'],'trace')
        same(direct.solve(z),snapshot('direct')['4_2_22'],'direct')
        same(sanity.raw(z),snapshot('controls')['raw']['4_2_22'],'typed')
        log('4_2_22 direct, controls and trace MATCH')
    rcases=sorted(models) if mode=='full' else cases if mode=='core' else ['4_2_22','6_2_222']
    for k in rcases:
        same(catalog.certify_ranks(models[k]),saved[k],'orbit '+k)
        if any(len(v)>1 for z in saved[k].values() for v in z['directions'].values()):
            log('Jordan strata MATCH',k)
    log('Rebuilt',len(gts),'GT models,',len(ds),'species models and',len(rcases),'rank lists.')
    import structure_checks
    structure_checks.check(mode,log)
    import forests,last_checks,more_colour
    if mode!='quick':
        log('Forest and inverse realization MATCH',forests.verify())
        last_checks.verify(mode,log)
        more=more_colour.run(full=(mode=='full'))
        stored=snapshot('smith_colour')
        assert all(v==stored[k] for k,v in more.items())
        if mode=='full':assert more==stored
        log('Highest-entry Smith recursion MATCH',more['distinct_primary_pairs'],'distinct primary pairs')
    log('PASS',mode)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--quick',action='store_true')
    modes.add_argument('--core',action='store_true')
    ns=parser.parse_args()
    run('quick' if ns.quick else 'core' if ns.core else 'full')
