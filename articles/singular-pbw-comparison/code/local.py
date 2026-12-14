"""Elimination from all nine spectral coefficients. No baseline imports."""
from collections import defaultdict,Counter
from itertools import combinations,product,combinations_with_replacement
from math import comb
from exact import *
from pathlib import Path

def wedge(i,j):
    if i==j:return None,0
    return (i,j) if i<j else (j,i), 1 if i<j else -1

class Exterior:
    def __init__(self,n):
        self.n=n
        self.pairs=list(combinations(range(1,n+1),2))
        self.number={p:i for i,p in enumerate(self.pairs)}
        self.d=len(self.pairs)
        self.lies={(i,j):self.lie(i,j) for i in range(1,n+1) for j in range(1,n+1)}
        # Casimir formula, followed by independent shuffle test.
        omega=defaultdict(dict)
        for (i,j),M in self.lies.items():
            for (a,k),x in M.items():
                for (b,l),y in self.lies[j,i].items():
                    addto(omega[k,l],(a,b),x*y)
        self.C={}
        self.right={}
        self.cross=defaultdict(list)
        I=range(self.d)
        for i,j in product(I,repeat=2):
            z=plus({(i,j):1},{(j,i):1},scale(omega[i,j],-1))
            a,b=self.pairs[i],self.pairs[j]
            actual={}
            if not set(a)&set(b):
                for s,t in combinations(range(4),2):
                    c=a+b
                    k=[p for p in range(4) if p not in (s,t)]
                    l,sg=wedge(c[s],c[t])
                    m,tg=wedge(c[k[0]],c[k[1]])
                    actual[self.number[l],self.number[m]]=sg*tg*(-1)**(s+t-1)
            check(z==actual,'Casimir versus six shuffles')
            self.C[i,j]=actual
            # coefficients 2P, 2I+P-C=I+Omega, I
            for h,R in enumerate(({(j,i):2},plus({(i,j):1},omega[i,j]),{(i,j):1})):
                self.right[h,i,j]=list((k,l,z) for (k,l),z in sorted(R.items()))
                for (k,l),z in R.items():self.cross[k,j].append((h,i,l,z))
        for i,j in product(I,repeat=2):
            check(plus(*(scale(self.C[k],v) for k,v in self.C[i,j].items()))==scale(self.C[i,j],6))
    def lie(self,i,j):
        res={}
        for h,(a,b) in enumerate(self.pairs):
            if j!=a and j!=b:continue
            pair,sign=wedge(i if a==j else a, i if b==j else b)
            if sign:res[self.number[pair],h]=sign
        return res
    def label(self,k):
        return [list(self.pairs[i]) for i in k]
    def start(self,t):
        n=self.n
        return {(self.number[1,2+j], self.number[n-t,n-t+1+j]):1 for j in range(t)}
    def gauge(self,K):
        L=[K]
        for H in self.lies.values():
            z={}
            for (i,j),x in H.items():
                for (a,b),y in K.items():
                    if j==a:addto(z,(i,b),x*y)
                    if b==i:addto(z,(a,j),-x*y)
            L.append(z)
        opts=sorted(set().union(*L),key=lambda k:(k[1]!=min(j for i,j in K),k[0],-k[1]))
        record=[]
        piv=echelon(({i:v[k] for i,v in enumerate(L) if k in v} for k in opts),track=record)
        gauge=[opts[x[0]] for x in record]
        check(set(K).issubset(gauge))
        check(len(piv)==len(echelon(L)))
        return gauge,record
    def raw(self,A,B,T):
        """Accumulate R_h A_1 R_k B_2 - A_2 R_k B_1 R_h by conjugating
        the inner product by the flip. Summing ordered pairs is essential."""
        for (i,a),x in A.items():
            for (j,b),y in B.items():
                p=prod(x,y)
                for k,m,l,z in self.cross[a,j]:
                    for h in (0,1,2):
                        for r,s,v in self.right[h,i,l]:
                            axpy(T[h,k,r,s,m,b],p,z*v)
                        for r,s,v in self.right[h,b,m]:
                            axpy(T[h,k,l,i,r,s],p,-z*v)
    def solve(self,t):
        n=self.n
        K=self.start(t)
        gauge,orec=self.gauge(K)
        I=range(self.d)
        # Under diagonal conjugation K0 has the maximum difference.
        def wt(i):
            if t==1:return 1 if i<=2 else (-1 if i>=n-1 else 0)
            return (2 if i==1 else -2 if i==n-t else 1 if i<=t+1 else -1 if i>n-t else 0)
        w=[wt(i)+wt(j) for i,j in self.pairs]
        top=max(w)-min(w)
        delta=lambda k:top-w[k[0]]+w[k[1]]
        remain=[k for k in product(I,repeat=2) if k not in gauge]
        check(min(map(delta,remain))>0)
        G=defaultdict(dict)
        G[0]={k:mono() for k in K}
        T=defaultdict(dict)
        self.raw(G[0],G[0],T)
        check(not any(T.values()))
        rows=[]
        par=[]
        weights=[]
        cert=[]
        for h in range(1,4*top+1):
            local=[k for k in remain if delta(k)==h]
            J=len(par)
            G[h]={k:mono(J+j) for j,k in enumerate(local)}
            T=defaultdict(dict)
            for a in range(h+1):
                if G[a] and G[h-a]:self.raw(G[a],G[h-a],T)
            rel={};obs=[];proof=[]
            for key,z in sorted(T.items()):
                if not z:continue
                check(all(sum(weights[i] if i<J else h for i in m)==h for m in z))
                while z:
                    lin=[i for i in z if len(i)==1 and i[0]>=J]
                    if not lin:obs.append(z);break
                    i=max(lin)[0]
                    c=z.pop((i,))
                    if i in rel:axpy(z,rel[i],c)
                    else:
                        rel[i]=div(z,-c)
                        proof.append([list(key),self.label(local[i-J]),str(c)])
                        break
            subs={}
            for j,k in enumerate(local):
                if J+j not in rel:
                    subs[J+j]=mono(len(par))
                    par.append(k);weights.append(h)
                else:
                    r={}
                    for m,v in rel[J+j].items():
                        if len(m)==1 and m[0]>=J:axpy(r,subs[m[0]],v)
                        else:addto(r,m,v)
                    subs[J+j]=r
            G[h]={k:subs[J+j] for j,k in enumerate(local) if subs[J+j]}
            pp=expand(echelon(obs,True))
            rows.extend(pp)
            if local or pp:
                cert.append(dict(weight=h,unknowns=len(local),pivots=len(rel),free=len(par)-J,
                    residual_rank=len(pp),residual_sha256=digest(rows_view(pp)),minor=proof))
        r=sum(x['pivots'] for x in cert)
        check(r+len(par)+len(gauge)==self.d**2)
        return dict(N=n,t=t,representative=[self.label(k) for k in K],
                ambient=self.d**2,jacobian_rank=r,affine_tangent=self.d**2-r,orbit=len(gauge),
                gauge=[self.label(k) for k in gauge],orbit_witness=orec,
                linear_modes=[self.label(k) for k in par],weights=weights,elimination=cert,
                residual_by_degree=dict(Counter(len(next(iter(p))) for p in rows)),
                output_chart=[[self.label(k), rows_view([v])[0]] for g in G.values() for k,v in g.items()]),rows,par,G


def quo(a,b):
    a=list(a)
    for x in b:
        if x not in a:return None
        a.remove(x)
    return tuple(a)

class Standard:
    """Homogeneous Buchberger reduction, degree then graded reverse lexicographic.
    Within a degree the lexicographically largest sorted tuple leads."""
    def __init__(self,gens):
        self.P={};self.pairs=0
        from collections import deque
        todo=deque()
        def insert(z):
            if z:
                t=max(z)
                self.P[t]=div(z,z.pop(t))
                for m in self.P:
                    if m!=t and set(m)&set(t):todo.append((t,m))
        for r in sorted(expand(echelon(gens,True)),key=lambda p:len(next(iter(p)))):
            insert(self.reduce(r))
        while todo:
            a,b=todo.popleft();self.pairs+=1
            lcm=tuple(sorted((Counter(a)|Counter(b)).elements()))
            z=prod({quo(lcm,a):1},self.P[a])
            axpy(z,prod({quo(lcm,b):1},self.P[b]),-1)
            insert(self.reduce(z))
    def reduce(self,z):
        z=z.copy();out={}
        while z:
            t=max(z);v=z.pop(t)
            for m,f in self.P.items():
                if m[0]<t[0] or m[-1]>t[-1]:continue
                h=quo(t,m)
                if h is not None:
                    axpy(z,prod({h:1},f),-v)
                    break
            else:out[t]=v
        return out
    def hilbert(self,n,through):
        L=[()]
        counts=[1]
        nexts=defaultdict(list)
        for m in self.P:nexts[m[-1]].append(m[:-1])
        for _ in range(through):
            L=[z+(i,) for z in L for i in range(z[-1] if z else 0,n)
               if not any(quo(z,m) is not None for m in nexts[i])]
            counts.append(len(L))
        return counts

def chart61(E,par):
    r=range(2)
    bit=[(i,j) for i,j in product(r,repeat=2)]
    def p(i,j,a,b):return par.index((E.number[i+1,a+3],E.number[b+3,j+5]))
    def P(i,j):return [p(i,j,a,b) for a,b in bit]
    def ip(i,j,k,l,a,b):
        return plus(*(mono(p(i,j,a,h),p(k,l,h,b)) for h in r))
    gens=[]
    for (i,j),(k,l) in combinations(bit,2):
        x=P(i,j);y=P(k,l)
        for a,b in combinations(range(4),2):gens.append(plus(mono(x[a],y[b]),scale(mono(y[a],x[b]),-1)))
    for (i,j),(k,l) in combinations_with_replacement(bit,2):
        z=[ip(i,j,k,l,a,b) for a,b in bit]
        gens.extend([z[1],z[2],plus(z[0],scale(z[3],-1))])
    gens.append(plus(ip(0,0,1,1,0,0),scale(ip(0,1,1,0,0,0),-1)))
    tau=lambda i,j:plus(*(mono(p(i,j,h,h)) for h in r))
    theta=plus(prod(tau(0,0),tau(1,1)),scale(prod(tau(0,1),tau(1,0)),-1))
    return gens,theta

def local_case(n,t):
    E=Exterior(n)
    D,rs,par,G=E.solve(t)
    s=len(par)
    expected={(5,1):(87,13,9),(6,2):(206,19,17),(6,1):(196,29,13),
              (7,2):(414,27,23),(8,2):(746,38,29)}
    check(tuple(D[x] for x in ['jacobian_rank','affine_tangent','orbit'])==expected[n,t])
    nil={}
    if (n,t)==(6,1):
        generators,eta=chart61(E,par)
        check(len(generators)==67)
        check_same(generators,[r for r in rs if len(next(iter(r)))==2])
        nil=dict(element='det(tr P_ij)',order=2)
    elif (n,t)==(5,1):
        generators=[plus(mono(0,3),scale(mono(1,2),-1))]
    elif (n,t)==(6,2):
        generators=[mono(0,1)]
    else:
        q=n-6
        X=lambda i,j:i*(q+1)+j
        u=lambda i:X(i,q)
        v=lambda j:X(q,j)
        d=X(q,q)
        mat=lambda i,j:plus(*(mono(X(i,k),X(k,j)) for k in range(q)))
        c=mat(0,0)
        generators=[prod(c,mono(d))]
        generators += [plus(mat(i,j),scale(c,-int(i==j))) for i,j in product(range(q),repeat=2)]
        generators += [plus(*(mono(u(i),v(i)) for i in range(q)))]
        for i in range(q):
            generators += [mono(d,u(i)),mono(d,v(i)),plus(*(mono(X(i,j),u(j)) for j in range(q))),
                           plus(*(mono(v(j),X(j,i)) for j in range(q)))]
        for i,j,k in product(range(q),repeat=3):
            generators += [plus(mono(u(i),X(j,k)),mono(u(j),X(i,k))),plus(mono(X(i,j),v(k)),mono(X(i,k),v(j)))]
        eta=plus(*(mono(d,X(i,i)) for i in range(q)))
        nil=dict(element='d tr(X)',order=q+1)
    gb=Standard(generators)
    check(all(not gb.reduce(r) for r in rs),'residual outside target')
    bound=max(len(m) for r in generators for m in r)
    backward=Standard([r for r in rs if len(next(iter(r)))<=bound])
    check(all(not backward.reduce(r) for r in generators),'target outside residual')
    H=gb.hilbert(s,5)
    f=D['orbit']
    D.update(standard=dict(coordinates=s,generators=rows_view([r for r in generators if r]),
        forward_pairs=gb.pairs,reverse_pairs=backward.pairs,
        leading_monomials=[list(m) for m in sorted(gb.P)],both_inclusions=True,
        transverse_hilbert=H,hilbert=[sum(H[j]*comb(f+i-j-1,i-j) for j in range(i+1)) for i in range(6)]))
    if nil:
        y=mono()
        for i in range(1,nil['order']+1):
            y=gb.reduce(prod(y,eta))
            check((not y)==(i==nil['order']))
            nil[f'power_{i}_nf']=rows_view([y])[0]
        if (n,t)==(6,1):check(all(not gb.reduce(prod(mono(i),eta)) for i in range(16)))
        D['nilpotent']=nil
    if (n,t)==(6,1):
        h=lambda i:0 if i<0 else comb(i+2,2)+int(i>0)
        check(H==[comb(i+3,3)*h(i)-comb(i+1,3)*h(i-2) for i in range(6)])
    return D

if __name__=='__main__':
    import sys
    for a in sys.argv[1:] or ['51','62','61','72','82']:
        n,t=map(int,a)
        z=local_case(n,t)
        print(n,t,z['standard']['transverse_hilbert'],z['standard']['forward_pairs'],z['standard']['reverse_pairs'],flush=True)

