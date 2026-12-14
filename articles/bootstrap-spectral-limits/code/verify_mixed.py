"""One-command replay of all results depending on the mixed numerical data."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json, time, argparse
import flint
from flint import arb, ctx
import verify_mass, verify_currents, sanity, verify_family
from true_jets import require,exact
from mixed import load_spec
from verify_square import verify

D=Path(__file__).resolve().parents[1]/'certificates'
# bits, first omitted descendant level, maximum tail, minimum seed, lower and upper omitted coefficient
TABLE={
    15:(256,232,'2.77e-31','1.52e-13','9.56e-6','9.57e-6'),
    17:(272,256,'2.81e-32','2.87e-17','2.13e-6','2.14e-6'),
    19:(300,258,'4.17e-29','1.10e-17','3.89e-7','3.90e-7'),
    21:(304,268,'4.26e-31','9.54e-16','2.24e-8','2.25e-8')
}


def square(N,log):
    bits,H,tail,x0,lo,hi=TABLE[N]
    path=D/f'ising{N}.json'
    spec=load_spec(path)
    require(max(F(d) for _,d,_,_ in spec['rays'])<=43 and
            max(j for _,_,j,_ in spec['rays'])<=34,'reported range')
    stats=verify(path,N,H,bits,progress=True)
    require(stats['extended_tail']<exact(tail),'tail threshold')
    require(stats['min_seed']>exact(x0),'weight threshold')
    require(stats['defect']<exact('3e-27') and stats['relative_error']<exact('2e-26'),'inverse')
    require(stats['unscaled_residual']<exact('5e-38'),'residual')
    require(exact(lo)<stats['next_sigma']<exact(hi),'omitted jet')
    log[str(N)]={'file':path.name,'sha256':sha256(path.read_bytes()).hexdigest(),
                 'first_omitted_level':H,'precision_bits':bits,
                 'rays':len(spec['rays']),'diagnostics':{k:v.str(22) for k,v in stats.items()}}


def box(log):
    path=D/'box15.json'
    rays=verify_family.load_rays(path)
    ctx.prec=256
    ctx.cap=5
    even=Counter((d,j) for t,d,j,*_ in rays if t=='e')
    odd=[(d,j) for t,d,j,*_ in rays if t=='o']
    require(len(rays)==289 and len(odd)==100 and len(even)==111,'labels')
    require(sum(n==1 for n in even.values())==58,'even ranks')
    require(min(d for d,j in even if j==2)==F('5.48915'),'spin gap')
    for table,lo,hi,spin in [(even,'3','31.75',30),(odd,'2.0001','31.5001',29)]:
        require(min(d for d,j in table)==F(lo) and max(d for d,j in table)==F(hi)
                and max(j for d,j in table)==spin,'reported ranges')
    t0=time.monotonic()
    def say(k,j):
        print('family',k,j,round(time.monotonic()-t0,1),flush=True)
    stats=verify_family.verify(*verify_family.family(rays,15,216,say))
    verify_family.check(stats)
    require(stats['margin']>exact('.12524'),'margin')
    for k,y in {'defect':'.054534','residual':'.000322','correction':'.000341',
                'defect_remainder':'1.72e-10','residual_remainder':'5.48e-9'}.items():
        require(stats[k]<exact(y),'reported '+k)
    # Scaling of the degree-j homogeneous terms and Cauchy remainder.
    a=F(57,50)
    R=verify_family.DEG
    from param_jets import RADIUS
    require(a**(R+1)*(RADIUS-1)/(RADIUS-a)<2,'Cauchy enlargement')
    require(1-a*(1-F('.12524'))>F('.0027') and
            2*a*F('.000322')/(1-2*F('.054534'))<F('.00083'),'larger box')
    log['box']={'file':path.name,'sha256':sha256(path.read_bytes()).hexdigest(),
               'order':15,'first_omitted_level':216,'precision_bits':256,
               'diagnostics':{k:v.str(22) for k,v in stats.items()}}
    say('complete',len(rays))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--only',choices=['quick','box']+list(map(str,TABLE)))
    p.add_argument('--json',type=Path)
    args=p.parse_args()
    log={'python_flint':flint.__version__}
    if args.only in (None,'quick'):
        log['mass']=verify_mass.run()
        log['current_ranks']=verify_currents.run()
        sanity.tests()
        log['sanity']='passed'
    if args.only in (None,'box'):
        box(log)
    for N in TABLE:
        if args.only in (None,str(N)):
            square(N,log)
    if args.json:
        args.json.write_text(json.dumps(log,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('PASS',args.only or 'all mixed checks')


if __name__=='__main__':
    main()

