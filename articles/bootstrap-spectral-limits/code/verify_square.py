"""Square-support check. The first omitted odd derivative is evaluated too."""
from pathlib import Path
import time
from flint import ctx, arb, arb_mat
from mixed import load_spec, build, certify, require, exact, inf_norm


def verify(path=None,N=15,H=232,bits=256,progress=False):
    ctx.prec=bits
    start=time.monotonic()
    if path is None:
        path=Path(__file__).resolve().parents[1]/'certificates'/'ising15.json'
    spec=load_spec(path)
    require(spec['order']==N and spec['fixed'],'square support')
    m=(N+1)*(N+3)//8
    k=(N+3)*(N+5)//8
    extended=dict(spec,order=N+2)
    M,b,tail=build(extended,H,show=(lambda j:print('column',j,flush=True) if j%50==0 else None) if progress else None)
    rows=[i*k+j for i in range(3) for j in range(m)]+list(range(3*k,3*k+2*m))
    S=arb_mat([[M[i,j] for j in range(5*m)] for i in rows])
    t=arb_mat([[b[i,0]] for i in rows])
    P,x,stats=certify(S,t)
    rel=stats['relative_error']
    y=arb_mat([[v*(arb(1)+arb(0,rel.upper()))] for v in x.entries()])
    R=M*y-b
    require(all(R[i,0].contains(0) for i in rows),'inconsistent enclosure')
    stats.update(next_sigma=R[m,0],next_epsilon=R[k+m,0],
                 next_alternating=R[2*k+m,0],extended_tail=tail)
    require(not stats['next_sigma'].contains(0),'inconclusive first omitted jet')
    if progress:
        for name,val in stats.items():
            print(name,val.str(17))
        print('verified',N,'and failure on the fixed rays at',N+2,'seconds',round(time.monotonic()-start,2))
    return stats

if __name__=='__main__':
    verify(progress=True)

