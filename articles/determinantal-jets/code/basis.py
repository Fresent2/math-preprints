"""Direct independence of the explicit bases of J, by ordinary coefficient rows."""
from rank_three import *

@cache
def weak(n,e,gap=0):
    if not n:return ((),) if e==0 else ()
    if e<gap*n*(n-1)//2:return ()
    return tuple((u,)+tuple(u+gap+x for x in T)
                 for u in range(e//n+1)
                 for T in weak(n-1,e-n*u-(n-1)*gap,gap))

def color_graph(kind):
    if kind=='contracted':
        ind='xyzpvrab'
        labels='xpyzvbar'
        edges=['xy','xr','yr','xv','yp','zr','xb','ya','pb']
        L=tuple(ind.index(i) for i in labels)
        E=tuple(sorted(tuple(sorted(labels.index(i) for i in y)) for y in edges))
    else:
        L=tuple(range(1,9))
        E=tuple((i,j) for i,j in combinations(range(8),2)
                if L[i]//3<L[j]//3 and L[i]%3>L[j]%3)
    check(len(E)==9 and len(set(E))==9)
    return L,E

def lists(kind,d,e):
    L,E=color_graph(kind)
    for j in range(d//2+1):
        for scalars in range((d-2*j if kind=='twisted' else 0)+1):
            rem=d-2*j-scalars
            if j*(j-1)+j*rem+scalars*(scalars-1)//2>e:continue
            for n in compositions(8,rem):
                shifts=[sum(n[y] for x,y in E if x==i) for i in range(8)]
                offset=sum(a*b for a,b in zip(shifts,n))+j*rem
                left=e-offset
                if left<j*(j-1)+scalars*(scalars-1)//2:continue
                active=[(i,c) for i,c in enumerate(n) if c]
                for parts in compositions(2+len(active),left):
                    factors=[weak(s,t) for (i,s),t in zip(active,parts[2:])]
                    for R in weak(scalars,parts[0],1):
                        for B in weak(j,parts[1],2):
                            for U in product(*factors):
                                yield R,tuple(x+rem for x in B),tuple((L[i],x+shifts[i])
                                      for (i,s),T in zip(active,U) for x in T)

def sym(v,I):return tuple(sorted(v+I))
def x(i,t):return {((t,i),):1}

@cache
def X(kind,i,t):
    if kind=='sl3' and i==8:return scaled(total([x(0,t),x(4,t)]),-1)
    if kind=='twisted':
        a=scaled(x(i,t),3)
        if i%4==0:a=difference(a,tr(t))
        return a
    return x(i,t)

@cache
def tr(t):return total(x(i,t) for i in (0,4,8))

@cache
def marker(kind,t):
    if kind=='contracted':
        pairs=[(3,7,1),(4,6,-1)]
    else:
        pairs=[]
        for i,j in combinations(range(3),2):
            pairs.extend([(4*i,4*j,1),(3*i+j,3*j+i,-1)])
    return total(scaled(times([X(kind,i,h),X(kind,j,t-h)]),s)
                      for i,j,s in pairs for h in range(t+1))

def extra(kind,d,e):
    for R,B,Z in lists(kind,d,e):
        yield times([tr(i) for i in R]+[marker(kind,i) for i in B]+
                    [X(kind,i,t) for i,t in Z])

def test_basis(kind,d,e):
    weights,eq=presentation(kind)
    n=len(weights)
    T=defaultdict(list);V=defaultdict(list)
    W={}
    for z in mons(n,d,e):
        w=tuple(map(sum,zip(*(weights[x] for i,x in z))))
        V[w].append(z)
        W[z]=w
    for row in pol_rows(kind,n,eq,d,e):
        T[W[next(iter(row))]].append(row)
    b=0
    for row in extra(kind,d,e):
        w=W[next(iter(row))]
        check(all(W[v]==w for v in row))
        T[w].append(row)
        b+=1
    check(b==(nine if kind=='twisted' else eight)(d)[e],(kind,d,e,b))
    cert=[]
    for field in ((0,) if kind=='contracted' else (0,2)):
        ranks=[(w,*rank(T[w],V[w],field)) for w in sorted(V)]
        ex=sum(len(V[w])-r for w,r,v in ranks)
        check(ex==0,('basis',field,kind,d,e,ex))
        cert.append(dict(field='Q' if field==0 else 'F2',pivots=digest(ranks),codimension_after_adding_basis=ex))
    return dict(kind=kind,length=d,index=e,basis_size=b,monomials=len(W),checks=cert)
def run(quick=False):
    t=perf_counter()
    A=[]
    for kind in ['sl3','twisted','contracted']:
        for N in range(1,(5 if quick else (7 if kind=='twisted' else 8))+1):
            for d in range(1,N+1):
                A.append(test_basis(kind,d,N-d))
            mons.cache_clear()
            print('basis',kind,N,len(A),round(perf_counter()-t,2),flush=True)
    return dict(bases='J, theorem 7',tests=A)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'basis.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')

