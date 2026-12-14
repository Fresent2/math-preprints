"""Isolated replay. All new calculations live in a temporary directory.

The frozen inputs in the release are never overwritten. For the native path
compile counter.c separately, then pass the absolute file name using --lib.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PKG='symbolic_computations'
DB='knot_database'
EX='exact_certificates'
CODES='M6 M3 T6 T2 M0 V0 Y0 T0 Y3 E11'.split()


def compare(target,source):
    if not source.is_file():
        raise FileNotFoundError(f'Reference file missing: {source}')
    a,b=target.read_text('utf8'),source.read_text('utf8')
    if a==b:
        return
    if source.suffix=='.json' and json.loads(a)==json.loads(b):
        return
    if source.suffix=='.jsonl' and list(map(json.loads,a.splitlines()))==list(map(json.loads,b.splitlines())):
        return
    for k,(x,y) in enumerate(zip(a.splitlines(),b.splitlines()),1):
        if x!=y:
            raise AssertionError(f'{source} differs on line {k}\nnew {x[:240]}\nreference {y[:240]}')
    raise AssertionError(f'{source} differs in length or last newline')


def run(args,tmp):
    started=time.monotonic()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Do not disable Python assertions.')
    lib=['--lib',str(args.lib.resolve(strict=True))] if args.lib else []
    env=os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONUTF8']='1'
    env['OPENBLAS_NUM_THREADS']='1'
    env.pop('PYTHONPATH',None)
    shutil.copytree(ROOT/PKG,tmp/PKG,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (tmp/DB).mkdir()
    (tmp/EX).mkdir()
    inputs=set()
    def supply(name):
        f=Path(name)
        inputs.add(f)
        (tmp/f).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(ROOT/f,tmp/f)
    def task(name,*options):
        cmd=[sys.executable,'-X','utf8','-m',PKG+'.'+name,*options]
        print(f'\n[{time.monotonic()-started:.1f}s] {name}',*options,flush=True)
        subprocess.run(cmd,cwd=tmp,check=True,env=env)
    selected=args.mode=='selected'
    pick=['--selected'] if selected else []
    if args.mode in ('core','full','selected'):
        supply(Path(DB)/'source.jsonl')
        task('database',*pick)
        if selected:
            supply(Path(DB)/'classical.jsonl')  # only for the separate power and pairing checks
        task('links',*pick)
        if not selected:
            task('find_quandles')
        task('benchmark',*pick)
        task('amplify',*pick)
        task('twisted')
        task('scalar',*pick)
        task('chirality',*pick)
    if args.mode in ('core','full','algebra','selected'):
        if args.mode=='algebra':
            supply(Path(DB)/'classical.jsonl')
            task('twisted')
        task('witness427')
        task('infinite')
        task('certificates')
        task('supplement')
        task('even')
    if args.mode in ('audit','dual'):
        for f in (ROOT/DB).rglob('*'):
            if f.is_file():
                supply(f.relative_to(ROOT))
    if args.mode in ('selected','full'):
        task('oriented',*CODES,*lib,*pick)
        task('atlas',*lib,*pick)
    if args.mode in ('audit','full'):
        task('verify_atlas','--write')
    if args.mode=='dual' or (args.mode=='full' and args.dual):
        if not lib:
            raise ValueError('The optional dual replay requires --lib')
        task('dual',*lib,'--out',str(tmp/EX/'dual'),*CODES)
        task('four_arc',*lib)
    compared=[]
    for base in (DB,EX):
        for f in sorted((tmp/base).rglob('*')):
            if not f.is_file(): continue
            name=f.relative_to(tmp)
            if name in inputs: continue
            if name==Path(EX)/'dual'/'E11.json' and not (ROOT/name).is_file():
                # The extra direct-mirror replay was stopped before this digest
                # was produced. dual.py has already tested both arrays per row.
                print('E11 direct mirror self-check passed. No release digest for this optional check.')
                continue
            compare(f,ROOT/name)
            compared.append(str(name))
    if not compared:
        raise RuntimeError('No output files checked')
    print(f'\nPASS {len(compared)} output files agreed with the release in {time.monotonic()-started:.1f}s.')
    for name in compared: print(' ',name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['audit','algebra','selected','core','full','dual'])
    p.add_argument('--lib',type=Path,help='compiled native counter library, optional except for dual')
    p.add_argument('--dual',action='store_true',help='also verify both mirror histograms after a full run')
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='yang_baxter_') as folder:
        run(args,Path(folder))

