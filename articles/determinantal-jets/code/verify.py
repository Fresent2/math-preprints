"""Replay exact certificates without writing to the source tree.
Use --quick or --full. --only takes module names (without the .py suffix).
"""
import json,sys,hashlib,subprocess,os,time,importlib,argparse
from pathlib import Path
C=Path(__file__).resolve().parent
D=C.parent/'data'
A=C.parent/'audit'/'checks.json'
def sha(v):
    v=json.loads(json.dumps(v,ensure_ascii=False))
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dat(k):
    return D/({'leading':'leading_check','two_columns':'mixed'}.get(k,k)+'.json')
def single(k,q):
    x=importlib.import_module(k)
    if q and k=='jets':return x.count(2,9,2)
    return x.run(quick=q)
def replay(q,keys,init=False):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONHASHSEED='0')
    rows={} if init and not A.exists() else json.loads(A.read_text(encoding='utf8'))
    keys=keys or sorted(rows) or sorted(p.stem for p in C.glob('*.py') if p.stem not in ('coefficients','verify') and dat(p.stem).exists())
    for k in keys:
        t=time.perf_counter()
        if not k.isidentifier() or not (C/(k+'.py')).is_file():raise ValueError(k)
        ref=sha(json.loads(dat(k).read_text(encoding='utf8')))
        if not init and rows[k]['full']!=ref:raise ValueError(('changed record',k))
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child',k,'--quick' if q else '--full'],env=env,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        if p.returncode or not p.stdout.strip().splitlines()[-1].startswith('sha='):
            print(p.stdout[-3000:],flush=True)
            raise ValueError((k,p.returncode))
        h=p.stdout.strip().splitlines()[-1].split('=')[1]
        if init:
            if not q:raise ValueError('expect quick')
            rows[k]=dict(quick=h,full=ref)
            A.write_text(json.dumps(rows,sort_keys=True,indent=2)+'\n',encoding='utf8')
        if h!=rows[k]['quick' if q else 'full']:
            print(p.stdout[-1000:],flush=True)
            raise ValueError(('digest mismatch',k,h,rows[k]))
        print(k,('reference' if init else 'PASS'),h,round(time.perf_counter()-t,3),flush=True)
    print(('quick' if q else 'full'),len(keys),'exit 0',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    m=a.add_mutually_exclusive_group()
    m.add_argument('--quick',action='store_true')
    m.add_argument('--full',action='store_true')
    a.add_argument('--only',nargs='+')
    a.add_argument('--child',help=argparse.SUPPRESS)
    args=a.parse_args()
    if args.child:
        print('sha='+sha(single(args.child,not args.full)))
    else:replay(not args.full,args.only)

