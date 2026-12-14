"""Exact four-dimensional lattice certificates. No optimizer or floating point.
The data are integer orbit coefficients and lists of (twist offset, spin)
pairs. Polynomial positivity is replayed on the full nonnegative lattice.
"""
import argparse
import hashlib
import json
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations, product
from math import comb, gcd, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'certificates'/'lattice4.json'
END = {4:5,5:16,6:63,7:168,8:265,9:388,10:1123,11:2414,12:2415}

def require(test, msg):
    if not test:
        raise ArithmeticError(msg)

@lru_cache(None)
def orbits(m):
    return tuple((m-j-k,j,k) for k in range(m//3+1)
                 for j in range(k,(m-k)//2+1) if j+k>=2)

@lru_cache(None)
def split(j,k):
    # Direct binomial expansion in x. Put x^2 = X + 1/4.
    e,o = {},{}
    for b,c in product(range(j+1),range(k+1)):
        d = b+c
        h = Q(comb(j,b)*comb(k,c)*(-1)**(j-b),2**(j+k-d))
        table = o if d%2 else e
        for a in range(d//2+1):
            v = h*comb(d//2,a)/4**(d//2-a)
            table[a] = table.get(a,0)+v
    return e,o

@lru_cache(None)
def orbit_matrix(part):
    m = sum(part)
    out = {}
    for _,j,k in sorted(set(permutations(part))):
        e,o = split(j,k)
        for f,add,h in [(e,0,4**m),(o,0,-4**(m-1)),(o,1,-4**m)]:
            for a,b in product(f,repeat=2):
                key = a+add,b
                out[key] = out.get(key,0)+h*f[a]*f[b]
    require(all(a<=(m+1)//2 and b<=m//2 and c.denominator==1
                for (a,b),c in out.items() if c),'gamma')
    return tuple((a,b,int(c)) for (a,b),c in out.items() if c)

def combined(m,weights):
    require(len(weights)==len(orbits(m)) and
            all(type(t) is int for t in weights),'weight format')
    G = {}
    for part,w in zip(orbits(m),weights):
        for i,j,g in orbit_matrix(part):
            G[i,j] = G.get((i,j),0)+w*g
    return [(i,j,w) for (i,j),w in G.items() if w]

def pivots(T,m):
    require(T>0 and (m+T)%2==1, 'parity')
    return (T-(m%2),T-1+(m%2),(m+1)//2,m//2)

def steps(k,p,a,even):
    # The ith entry is the variable numerator of length a-i times
    # all omitted denominators. The common denominator is strictly positive.
    result = [1]
    for r in range(p,p+2*a,2):
        result.append(result[-1]*4*(k-r)*(k+r-1))
    result.reverse()
    d = 1
    for i in range(1,a+1):
        d *= (p+2*(a-i)+even)**2
        result[i] *= d
    return result

def slots(T,m,b,L):
    p,v,A,B = pivots(T,m)
    t = T+b
    k,l = (t+L,t-1) if t%2 else (t-1,t+L)
    return (steps(k,p,A,0),steps(l,v,B,1),1 if t%2 else -1)

def evaluate(z,terms):
    X,Y,sign = z
    return sign*sum(c*X[i]*Y[j] for i,j,c in terms)

def row(T,m,point):
    b,L = point
    require(type(b) is int and type(L) is int and b>=0 and L>=0 and L%2==0,
            'inadmissible row')
    z = slots(T,m,b,L)
    return [evaluate(z,orbit_matrix(a)) for a in orbits(m)]

def deltas(v):
    u = list(v)
    f = []
    while u:
        f.append(u[0])
        u = [y-x for x,y in zip(u,u[1:])]
    return f

def step(u):
    return [a+b for a,b in zip(u,u[1:])]+[u[-1]]

def quadrant(T,m,terms,e):
    D,J = 2*m-2,2*((m+1)//2)
    table = [deltas(evaluate(slots(T,m,2*x+e,2*y),terms)
                    for y in range(J+1)) for x in range(D+1)]
    A = [deltas(c) for c in zip(*table)]
    require(all(not any(r[D-j+1:]) for j,r in enumerate(A)),'total degree')
    A = [u[:D-j+1] for j,u in enumerate(A)]
    top = 0
    prefix = 0
    for x in range(120001):
        require(A[0][0]>0,f'nonpositive scalar {T,m,e,x}')
        if all(min(c)>=0 for c in A):
            return x,top,prefix
        v = [c[0] for c in A]
        for y in range(120001):
            require(v[0]>0,f'nonpositive weight {T,m,e,x,y}')
            if min(v)>=0:
                break
            v = step(v)
        else:
            raise ArithmeticError('no spin tail')
        top = max(top,y)
        prefix += y+1
        A = [step(c) for c in A]
    raise ArithmeticError('no twist tail')

def primal(cert,verbose):
    report = {}
    require(len(cert)==2415,'coverage')
    for T,(m,W) in enumerate(cert,1):
        require(END.get(m-2,-1)<T<=END[m],'wrong threshold')
        H = combined(m,W)
        q = report.setdefault(m,dict(cases=0,x=0,y=0,rows=0,prefix=0))
        q['cases'] += 1
        for e in [0,1]:
            x,y,n = quadrant(T,m,H,e)
            q['x'] = max(q['x'],x)
            q['y'] = max(q['y'],y)
            q['rows'] += x
            q['prefix'] += n
        if verbose and T%100==0:
            print('certified through T =',T,flush=True)
    return report

def divide(a,b):
    q,r = divmod(a,b)
    require(not r,'inexact elimination')
    return q

def minors(rows):
    # Rectangular Bareiss elimination. The last cofactor fixes the scale.
    r = len(rows)-1
    A = [list(c) for c in zip(*rows)]
    require(len(A)==r and all(len(w)==r for w in rows),'circuit shape')
    prev,sign = 1,(-1)**r
    for i in range(r):
        if not A[i][i]:
            j = next((k for k in range(i+1,r) if A[k][i]),None)
            require(j is not None,'singular minor')
            A[i],A[j] = A[j],A[i]
            sign = -sign
        pivot = A[i][i]
        for j in range(i+1,r):
            for k in range(i+1,r+1):
                A[j][k] = divide(pivot*A[j][k]-A[j][i]*A[i][k],prev)
            A[j][i] = 0
        prev = pivot
    v = [0]*r+[sign*prev]
    for i in range(r-1,-1,-1):
        v[i] = divide(-sum(A[i][k]*v[k] for k in range(i+1,r+1)),A[i][i])
    require(all(sum(b*c for b,c in zip(v,col))==0 for col in zip(*rows)),
            'dependence')
    return v

def averaged(T,m,point,slope,q):
    # At each step use a common uniform value on {0,...,q-1} to
    # round both components of the drift. The multiplicities below
    # are counted by interval lengths. D+2 samples include one check.
    D = 2*m
    b,L = point
    require(type(q) is int and q>0 and all(type(j) is int and j>=0
            for j in slope),'slope')
    ends = sorted(set([0,q]+[j%q for j in slope]))
    cuts = sorted(set([q-x for x in ends]))
    law = [(2*((slope[0]+x)//q),2*((slope[1]+x)//q),y-x)
           for x,y in zip(cuts,cuts[1:])]
    dist = {(b,L):1}
    samples = []
    for n in range(D+2):
        require(sum(dist.values())==q**n,'mass')
        C = [0]*len(orbits(m))
        new = {}
        for z,k in dist.items():
            for i,v in enumerate(row(T+2*n,m,z)):
                C[i] += k*v
            for d,e,w in law:
                pt = z[0]+d,z[1]+e
                new[pt] = new.get(pt,0)+k*w
        samples.append([v*q**(D+1-n) for v in C])
        dist = new
    scale = gcd(*(v for c in samples for v in c))
    require(scale>0,'zero functional')
    cols = [deltas(v//scale for v in col) for col in zip(*samples)]
    require(all(c[-1]==0 for c in cols),'row degree')
    return [c[:-1] for c in cols]

def tail(m,v):
    T,Z,A,q = v
    r = len(orbits(m))
    require(len(Z)==len(A)==r+1,'tail shape')
    series = [averaged(T,m,point,slope,q) for point,slope in zip(Z,A)]
    table = []
    for n in range(2*m*r+1):
        R = [[col[0] for col in data] for data in series]
        table.append(minors(R))
        series = [[step(col) for col in data] for data in series]
    h = 1 if table[0][0]>0 else -1
    coeff = [deltas(h*x for x in col) for col in zip(*table)]
    require(all(c[0]>0 and min(c)>=0 for c in coeff),'minor sign')
    return dict(first=T,rows=r+1,denominator=q,bound=2*m*r,
                degrees=[max(j for j,u in enumerate(c) if u) for c in coeff],
                positive=sum(u>0 for c in coeff for u in c),
                zeros=sum(u==0 for c in coeff for u in c))

def dual(cert,verbose):
    summary={}
    for m in range(5,11):
        lo = END[m]+2
        t = lo
        groups = cert['finite'][str(m)]
        for start,end,z in groups:
            require(t==start<=end and (end-t)%2==0,'missing interval')
            while t<=end:
                v = minors([row(t,m,p) for p in z])
                require(min(v)>0 or max(v)<0,f'minor signs {m,t}')
                t+=2
        report = dict(groups=len(groups),explicit=(t-lo)//2)
        if m<10:
            a = cert['tails'][str(m)]
            require(t==a[0],'missing continuation')
            report['tail'] = tail(m,a)
        else:
            require(t==2417,'degree ten range')
        summary[m] = report
        if verbose:
            print('dual',m,report,flush=True)
    return summary

@lru_cache(None)
def triangular(n,b,N):
    # Expand z^n (1-z)^(-b) directly in K_k, without the wedge transform.
    c = [Q(0)]*(N+1)
    h = Q(1)
    for i in range(n,N+1):
        c[i] = h
        h *= (b+i-n)/(i-n+1)
    for k in range(max(1,n),N+1):
        v = c[k]
        for i in range(k+1,N+1):
            v *= Q((i-1)**2,(k+i-1)*(i-k))
            c[i] -= v
    return c

def check_blocks():
    # No published block tables are needed. Compare on a full triangular
    # interpolation grid for each orbit, including those eliminated at infinity.
    comparisons = 0
    for m in range(2,14):
        for T in (1+m%2,3+m%2):
            p,v,A,B = pivots(T,m)
            D = 2*m
            N = T+2*D+1
            f = triangular(p,Q(p,2),N)
            g = [x-y/2 for x,y in zip(triangular(v,Q(v+1,2),N),
                                      triangular(v+1,Q(v+1,2),N))]
            den = (4**m*prod((p+2*i)**2 for i in range(A))
                   *prod((v+1+2*j)**2 for j in range(B)))
            for orbit in ((m,0,0),(m-1,1,0))+orbits(m):
                G = orbit_matrix(orbit)
                sources = [(triangular(T+i,Q(T+m,2)-j,N),
                            triangular(T+i-1,Q(T+m,2)-j,N))
                           for i,j,k in sorted(set(permutations(orbit)))]
                for e in [0,1]:
                    for i in range(D+1):
                        for j in range(D-i+1):
                            n = T+2*i+e-1
                            h = n+1+2*j
                            direct = sum(w[h]*u[n]-u[h]*w[n] for w,u in sources)
                            base = f[h]*g[n] if h%2 else f[n]*g[h]
                            v0 = evaluate(slots(T,m,e+2*i,2*j),G)
                            require(base>0 and v0*base==den*direct,
                                    f'K inversion {m,T,orbit,n,h}')
                            comparisons += 1
            triangular.cache_clear()
    return comparisons

def rejected():
    bad = 0
    for case in (lambda: row(1,4,(0,1)),lambda: row(1,4,(-1,0)),
                 lambda: row(2,4,(1,0)),lambda: minors([[1,1],[2,2],[0,1]]),
                 lambda: quadrant(1,4,combined(4,[-1,-1]),0),
                 lambda: quadrant(7,4,combined(4,[1,1]),1),
                 lambda: combined(4,[1,2,3]),lambda: combined(4,[True,1]),
                 lambda: averaged(3,4,[0,0],[-1,0],1)):
        try:
            case()
        except ArithmeticError:
            bad += 1
        else:
            raise ArithmeticError('unrejected bad input')
    return bad

def verify(path=DATA,verbose=False):
    raw = Path(path).read_bytes()
    cert = json.loads(raw)
    out = dict(sha256=hashlib.sha256(raw).hexdigest(),precision='exact integer and rational',
               checks_rejected=rejected(),dual=dual(cert,verbose))
    out['triangular_comparisons'] = check_blocks()
    if verbose:
        print('direct comparisons',out['triangular_comparisons'],flush=True)
    out['primal'] = primal(cert['primal'],verbose)
    return out

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--json',type=Path)
    parser.add_argument('--verbose',action='store_true')
    args = parser.parse_args()
    result = json.dumps(verify(verbose=args.verbose),indent=2)+'\n'
    if args.json:
        args.json.write_text(result,encoding='ascii')
    print(result,end='')

