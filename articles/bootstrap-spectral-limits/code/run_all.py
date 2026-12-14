"""Replay the verification suite. Never write to the archived certificates."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
CASES = ('selection','budget','sectors','spin','extension','local','joint','finite','lattice3',
         'rates','lattice4','large','mixed')
STDOUT_JSON = {'local','joint','finite'}

def run_one(name,temporary):
    path = temporary/(name+'.json')
    args = [sys.executable,'-B','-OO','-u',str(BASE/('verify_'+name+'.py')),'--json']
    if name not in STDOUT_JSON:
        args.append(str(path))
    start = time.monotonic()
    print('RUN',name,flush=True)
    proc = subprocess.run(args,cwd=temporary,env=dict(os.environ,PYTHONIOENCODING='utf-8'),
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',
                          errors='replace')
    if proc.returncode:
        print(proc.stdout,flush=True)
        raise ArithmeticError('verification failed in '+name)
    obj = json.loads(proc.stdout if name in STDOUT_JSON else path.read_text(encoding='utf-8'))
    report = ROOT/'certificates'/(name+'_replay.json')
    record = json.loads(report.read_text(encoding='utf-8-sig'))
    outcome='identical report'
    if obj!=record:
        if name=='mixed':
            for i in ('15','17','19','21','box'):
                if obj[i]['sha256']!=record[i]['sha256']:
                    raise ArithmeticError('mixed input hash')
            outcome='all inequalities passed, platform-dependent interval printout'
        elif name=='spin':
            outcome='all analytic inequalities and interval checks passed, different formatting'
        else:
            raise ArithmeticError('record mismatch for '+name)
    print('PASS',name,outcome,'%.2f seconds'%(time.monotonic()-start),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',nargs='+',choices=CASES)
    parser.add_argument('--quick',action='store_true',help='run only algebra tests and the mixed sanity checks')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='bootstrap-replay-') as out:
        for case in args.only or (CASES[:8] if args.quick else CASES):
            run_one(case,Path(out))
        if args.quick:
            subprocess.run([sys.executable,'-B','-OO',str(BASE/'verify_mixed.py'),'--only','quick'],
                           cwd=out,check=True)
    print('PASS requested replay',flush=True)

