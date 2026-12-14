"""Recompute and compare each certificate. Quick uses the explicit subcases below."""
import argparse,json,platform,hashlib,sys
from pathlib import Path
from time import monotonic
from datetime import datetime,timezone
from exact import digest,check,write_json
from run import data,ROOT,FILES,normalized
import sympy,mpmath

def subset(name,full):
    a=normalized(full)
    if name=='local_rings':
        a['charts']={k:a['charts'][k] for k in ('N5_S1','N6_S2')}
    elif name=='pbw_comparison':
        a['models']={k:a['models'][k] for k in ('n4_p2_D3','n5_p1_D3','n4_p1_D3')}
    elif name=='independent':
        a['artin']['paths']=a['artin']['paths'][:9]
        a['paths']['direct_paths']=a['paths']['direct_paths'][:3]
        for x in a['paths']['hilbert']:
            check(x['direct_weight_test_through']>=4)
            x['direct_weight_test_through']=4
        a['operators']['oscillator']=a['operators']['oscillator'][:2]
        a['operators']['one_site']=a['operators']['one_site'][:1]
    elif name=='series':
        cases=[]
        for m,z,N in [(1,False,6),(2,False,4),(3,True,4)]:
            row,=[v for v in a['series'] if v['m']==m and v['zero_torus_weight']==z]
            row['through']=N
            row['components']=row['components'][:N]
            cases.append(row)
        a['series']=cases
    elif name=='normal':
        a['parabolic']=a['parabolic'][:1]
    else:raise KeyError(name)
    return a

def difference(a,b,path=''):
    if type(a)!=type(b):return f'{path} type: {type(a)} vs {type(b)}'
    if a==b:return ''
    if isinstance(a,dict):
        if set(a)!=set(b):return f'{path} keys differ {sorted(set(a)^set(b))[:8]}'
        for k in a:
            if a[k]!=b[k]:return difference(a[k],b[k],path+'/'+k)
    if isinstance(a,list):
        if len(a)!=len(b):return f'{path} lengths differ {len(a)} vs {len(b)}'
        for i,(v,w) in enumerate(zip(a,b)):
            if v!=w:return difference(v,w,path+'/'+str(i))
    return f'{path}: {str(a)[:100]} vs {str(b)[:100]}'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--only',choices=FILES,action='append')
    p.add_argument('--log',type=Path,help='write a fresh, non-existing JSON log')
    args=p.parse_args()
    if args.log and args.log.exists():raise FileExistsError(args.log)
    audit=dict(mode='quick' if args.quick else 'full',
               start=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               python=platform.python_version(),system=platform.system(),
               sympy=sympy.__version__,mpmath=mpmath.__version__,
               source_sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest()
                  for q in sorted((ROOT/'code').iterdir()) if q.suffix in ('.py','.txt')},
               results=[])
    start=monotonic()
    try:
        for name in args.only or FILES:
            print('Starting',name,flush=True)
            t=monotonic()
            full=json.loads((ROOT/'data'/(name+'.json')).read_text(encoding='utf8'))
            expected=subset(name,full) if args.quick else full
            obj=data(name,args.quick)
            check(obj==expected and digest(expected)==digest(obj),
                  f'{name}: {difference(expected,obj)}')
            secs=round(monotonic()-t,3)
            audit['results'].append(dict(file=name+'.json',seconds=secs,
                 comparison='exact',canonical_sha256=digest(obj),
                 full_canonical_sha256=digest(full)))
            print('MATCH',name,digest(obj),secs,flush=True)
        audit['exit']=0
    except BaseException as exc:
        audit.update(exit=1,failure=type(exc).__name__+' '+str(exc)[:300])
        raise
    finally:
        audit['seconds']=round(monotonic()-start,3)
        if args.log:write_json(args.log,audit)
    print('PASS',audit['mode'],len(audit['results']),audit['seconds'],flush=True)
if __name__=='__main__':main()
