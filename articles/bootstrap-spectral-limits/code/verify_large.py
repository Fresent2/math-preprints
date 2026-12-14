"""Large-gap witnesses. Integer proof by projective interval subdivision."""
from verify_lattice4 import (DATA,combined,slots,evaluate,require,deltas,step)
from functools import lru_cache
from math import comb
from pathlib import Path
import json, argparse, hashlib

BIG = DATA.with_name('large.json')

def to_power(delta):
    # Nested Newton evaluation, multiplied by d!.
    d = len(delta)-1
    z = [delta[d]]
    fac = 1
    for i in range(d-1,-1,-1):
        fac *= (i+1)
        z = [fac*delta[i]-i*z[0]]+[a-i*b for a,b in zip(z,z[1:])]+[z[-1]]
    while len(z)>1 and z[-1]==0:
        z.pop()
    return z

@lru_cache(None)
def triangle(n):
    return [[comb(i,j) for j in range(i+1)] for i in range(n+1)]

def translate(c,h):
    if not h:
        return c
    b = [1]
    for _ in c:
        b.append(h*b[-1])
    t = triangle(len(c)-1)
    return [sum(c[i]*t[i][j]*b[i-j] for i in range(j,len(c))) for j in range(len(c))]

def project(c,h):
    # Coefficients of (1+t)^d F(h t/(1+t)).
    d = len(c)-1
    A = triangle(d)
    result = [0]*(d+1)
    r = 1
    for i,v in enumerate(c):
        w = v*r
        for j,n in enumerate(A[d-i]):
            result[i+j] += n*w
        r *= h
    return result

def proof(c,start,H,strict):
    # Disjoint integer intervals checked through real polynomial inequalities.
    f = translate(c,start)
    require(f[-1]>0 or (len(f)==1 and f[0]==0 and not strict),'infinite endpoint')
    stack = [(f,None)]
    leaves = 0
    while stack:
        g,h = stack.pop()
        require(g[0]>=int(strict),'lower endpoint')
        if h==0:
            leaves += 1
            continue
        if min(g)>=0:
            leaves += 1
            continue
        if h is None:
            b = H
            H *= 2
        else:
            p = project(g,h)
            require(p[-1]>=int(strict),'upper endpoint')
            if min(p)>=0:
                leaves += 1
                continue
            b = (h-1)//2
        stack.append((g,b))
        stack.append((translate(g,b+1),None if h is None else h-b-1))
    return leaves

def signcheck(T,m,W,e,cut):
    A = combined(m,W)
    D,J = 2*m-2,2*((m+1)//2)
    grid = [deltas(evaluate(slots(T,m,e+2*x,2*y),A) for y in range(J+1))
            for x in range(D+1)]
    B = [deltas(col) for col in zip(*grid)]
    outer = 0
    for j,c in enumerate(B):
        require(not any(c[D-j+1:]),'degree support')
        v = to_power(c[:D-j+1])
        require(max([0]+[k for k,r in enumerate(v) if r])<=D-j,'power')
        outer += proof(v,cut,T,j==0)
    inner = 0
    for x in range(cut):
        c = [r[0] for r in B]
        require(c[0]>0,'scalar')
        if min(c)>=0:
            inner += 1
        else:
            inner += proof(to_power(c),0,T,True)
        B = [step(r) for r in B]
    return [outer,inner]

def verify(path=BIG,verbose=False):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    require([(t,m) for t,m,w,q in data]==list(zip(
            [8000,16001,32000,64001,126000,252001,510000,1000001,2000000],
            range(13,22))),'witness range')
    out = []
    for t,m,w,q in data:
        require(len(q)==2 and all(type(v) is int and 0<=v<=20000 for v in q),'cuts')
        vals = [signcheck(t,m,w,e,q[e]) for e in [0,1]]
        out.append(dict(T=t,M=m,cuts=q,terminal_intervals=vals))
        if verbose:
            print(t,m,vals,flush=True)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),precision='exact integers',
                results=out)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--json',type=Path)
    parser.add_argument('--verbose',action='store_true')
    args = parser.parse_args()
    result = json.dumps(verify(verbose=args.verbose),indent=2)+'\n'
    if args.json:
        args.json.write_text(result,encoding='ascii')
    print(result,end='')

