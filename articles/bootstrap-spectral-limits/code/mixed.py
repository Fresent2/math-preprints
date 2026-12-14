"""Build the exact five sets of mixed crossing jets and validate a positive basis.

Input fractions are strings. No intermediate table of block values is trusted.
The matrix rows are coefficients, not derivatives multiplied by factorials.
"""
import json
from pathlib import Path
from fractions import Fraction as F
from flint import arb, arb_mat, ctx
from true_jets import exact, require, box, order, angular, identity, block

PARAM = ('a', 'b', 'c', 'd', 'T')
CENTER = dict(zip(PARAM, ('0.518148806','1.41262528','1.05185373','1.53244304','0.946538675')))


def load_spec(path):
    spec = json.loads(Path(path).read_text(encoding='utf-8'))
    N = spec['order']
    require(type(N) == int and N >= 1 and N % 2, 'order')
    require(spec['center'] == CENTER, 'wrong parameter center')
    require(type(spec['fixed']) == bool, 'mark option')
    m = (N+1)*(N+3)//8
    require(len(spec['rays'])+2*(not spec['fixed']) == 5*m, 'basis size')
    seen = set()
    for typ, dim, j, t in spec['rays']:
        require(typ in ('o','e') and type(j) == int and 0 <= j <= 60, 'invalid type')
        require(type(dim) == str and type(t) == str, 'non-rational data')
        D = F(dim)
        if j == 0:
            require(D >= 3, 'scalar gap')
        elif typ == 'o':
            require(D > j+1, 'odd unitarity')
        else:
            require(j % 2 == 0 and D >= (F(19,4) if j == 2 else j+1), 'even gap')
        require(t == '0' or typ == 'e', 'odd rank')
        key = (typ, D, j, F(t))
        require(key not in seen, 'duplicated ray')
        seen.add(key)
    return spec


def build(spec, H, radii=None, center=None, show=None):
    N = spec['order']
    radii = radii or {}
    center = center or spec['center']
    a,b,c,d,T = (box(center[k], radii.get(k, 0)) for k in PARAM)
    require(exact('1/2') < a <= exact('11/20') and exact('6/5') <= b <= exact('8/5'), 'external ranges')
    require(c > 0 and T > 0, 'coupling and Ward scale')
    delta = b-a
    mult = arb(2)**delta
    keys = order(N)
    odd = [(i,k) for i,k in keys if i % 2]
    m = len(odd)
    zero = [arb(0)]*m
    tab = angular(N, H+max([2]+[j for _,_,j,_ in spec['rays']]))
    def pick(jet, block_keys=odd):
        return [jet[u] for u in block_keys]
    I, J = identity(2*a, N), identity(2*b, N)
    rhs = [-x for x in pick(I)+pick(J)+zero+pick(I,keys)]
    cache = {}
    tails = []
    def ray(typ, D, j, label):
        key = typ, label, j
        if key in cache:
            return cache[key]
        if typ == 'e':
            (ja,jb), err = block(D,j,arb(0),arb(0), [(2*a,False),(2*b,True)],
                                tab,N,H,short=(j>0 and D==j+1))
            col = pick(ja),pick(jb),pick(ja, keys)
            tails.append(err)
        elif typ == 'o':
            (an,), en = block(D,j,delta,-delta, [(a+b,True)],tab,N,H)
            (ar,), er = block(D,j,-delta,-delta, [(a+b,False)],tab,N,H)
            col = zero+zero+[(-1)**j*x for x in pick(an)]+[
                (-1)**(i+1)*mult*ar[i,k] for i,k in keys]
            tails.extend([en, er])
        else:
            raise ValueError('ray sector')
        cache[key] = col
        return col
    def even(col, r, s, norm):
        ja,jb,jm = col
        return ([r*r*x/norm for x in ja] + [s*s*x/norm for x in jb]
               +zero+[r*s*x/norm for x in jm])
    eps = even(ray('e',b,0,'eps'), arb(1), d/c, arb(1))
    sig = ray('o',a,0,'sig')
    stress = even(ray('e',arb(3),2,'stress'),arb(1),b/a,arb(1))
    marks = [[x+y for x,y in zip(eps,sig)],stress]
    if spec['fixed']:
        rhs = [x-c*c*y-(a*a/T)*z for x,y,z in zip(rhs,*marks)]
        cols = []
    else:
        cols = marks
    for typ, dim, j, t in spec['rays']:
        base = ray(typ,exact(dim),j,dim)
        rho = exact(t)
        cols.append(base if typ == 'o' else even(base,arb(1),rho,1+rho*rho))
        if show:
            show(len(cols))
    return arb_mat(cols).transpose(),arb_mat([[x] for x in rhs]),max(tails)


def inf_norm(A):
    return max(sum((x.abs_upper() for x in r),arb(0)).upper() for r in A.tolist())


def certify(M,b, seed=None, inverse=None):
    """Radii for the positive relative coordinates X_i/seed_i, by a Neumann series."""
    n = M.ncols()
    P = M.mid().inv().mid() if inverse is None else inverse
    x = (P*b.mid()).mid() if seed is None else seed
    require(all(x[j,0] > 0 for j in range(n)), 'nonpositive midpoint solution')
    # Symmetric relative scaling is important for high energy small coefficients.
    D = arb_mat(n,n)
    R = arb_mat(n,n)
    for i in range(n):
        D[i,i] = x[i,0]
        R[i,i] = 1/x[i,0]
    E = R*(P*M)*D
    for i in range(n):
        E[i,i] -= 1
    r = M*x-b
    theta = inf_norm(E)
    eta = inf_norm(R*(P*r))
    require(theta < 1, 'defect bound failed: '+str(theta))
    rel = eta/(1-theta)
    require(rel < 1, 'positivity bound failed: '+str(rel))
    return P,x,dict(defect=theta, relative_residual=eta, relative_error=rel,
                    unscaled_residual=inf_norm(r), min_seed=min(x.entries()),
                    max_seed=max(x.entries()),inverse_norm=inf_norm(P))


def main():
    import argparse, time
    p = argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--levels', type=int, default=232)
    p.add_argument('--bits', type=int, default=256)
    p.add_argument('--save')
    p.add_argument('--radius')
    args = p.parse_args()
    spec = load_spec(args.path)
    r = {k:args.radius for k in PARAM} if args.radius else None
    ctx.prec = args.bits
    t = time.monotonic()
    M,b,tail = build(spec,args.levels,r,
                      show=lambda j:print('columns',j,round(time.monotonic()-t,1), flush=True) if j%40==0 else None)
    print('tail',tail,'time',time.monotonic()-t, flush=True)
    P,x,rep = certify(M,b)
    print('marks' if not spec['fixed'] else 'first unknowns',x[0,0],x[1,0])
    for field, qty in rep.items():
        print(field, qty.str(14))
    if args.save:
        data=[str(q.fmpq()) for q in x.entries()]
        Path(args.save).write_text(json.dumps(data, indent=1),encoding='utf8')
    print('verified', spec['order'],time.monotonic()-t)


if __name__ == '__main__':
    main()

