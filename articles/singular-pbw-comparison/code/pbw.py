"""Exact low-mode Macaulay tests in free associative words.

No projection of the algebra sets higher modes to zero. A finite row span
is checked against the entire commutative product presentation in each
degree, then against the independent residual presentation. See README.
"""
from functools import lru_cache
from pathlib import Path
from math import comb
from itertools import product,combinations_with_replacement
from collections import Counter,defaultdict
from exact import *

# A word key is (mode degree, negative length, tuple of letters).
# This order is multiplicative. Each letter has one-based mode, zero-based row and column.
one=(0,0,())
def cat(a,b):
    if a==one:return b
    if b==one:return a
    return (a[0]+b[0],a[1]+b[1],a[2]+b[2])

def flank(L,p,R):
    if L==R==one:return p
    return {cat(cat(L,k),R):v for k,v in p.items()}

def checksum(table):
    h=sha256()
    for k in sorted(table):
        h.update(encode([k,[[a,str(b)] for a,b in sorted(table[k].items())]]).encode('ascii'))
        h.update(b'\n')
    return h.hexdigest()

def include(p,table):
    """Insert one sparse rational row, return its leading column and pivot or None."""
    z=dict(p)
    while z:
        k=max(z)
        a=z.pop(k)
        if k in table:axpy(z,table[k],-a)
        else:
            table[k]=div(z,a)
            return k,a
    return None

def pad(basis,d,words):
    for lead in sorted(basis):
        row={lead:1,**basis[lead]}
        for a in range(d-lead[0]+1):
            for b in range(d-lead[0]-a+1):
                for L in words[a]:
                    for R in words[b]:
                        yield flank(L,row,R)

def symmetric_poly(n,d):
    """Number of commutative monomials for n new independent variables at every positive degree."""
    arr=[1]+[0]*d
    for j in range(1,d+1):
        arr=[sum(arr[k-l*j]*(comb(n+l-1,l) if l else 1) for l in range(k//j+1)) for k in range(d+1)]
    return arr

def conv(a,b,d):
    return [sum(a[j]*b[k-j] for j in range(k+1)) for k in range(d+1)]

def classical_residual(n,p,D,case):
    m=n-2*p
    if m==0:
        Y=[int(i%2==0) for i in range(D+1)]
        for j in range(4,D+1,2):
            for i in range(j,D+1):Y[i]+=Y[i-j]
        if case=='z2':Y=[Y[i]-(Y[i-2] if i>=2 else 0) for i in range(D+1)]
    else:
        ell=2 if case=='K' else 1
        letters=[[j*m*m+i for i in range(m*m)] for j in range(D+1)]
        def a(d,i,j):return letters[d][i*m+j]
        mons=[[()]]+[[] for _ in range(D)]
        for j in range(ell,D+1):
            for x in letters[j]:
                for k in range(j,D+1):
                    mons[k].extend(y+(x,) for y in mons[k-j])
        rs=[]
        if case=='theta':rs.append((1,plus(*(mono(a(1,i,i)) for i in range(m)))))
        for k in range(2*ell,D+1):
            def entry(i,j):
                z={}
                for h in range(ell,k-ell+1):
                    for l in range(m):
                        axpy(z,mono(a(h,i,l),a(k-h,l,j)),(-1)**(k-h-ell))
                return z
            scal=entry(0,0) if k%2==0 and not (case in ('z2','theta') and k==2) else {}
            for i,j in product(range(m),repeat=2):
                z=entry(i,j)
                if i==j:axpy(z,scal,-1)
                if z:rs.append((k,z))
        Y=[]
        for k in range(D+1):
            E=echelon(prod(f,{mon:1}) for j,f in rs if j<=k for mon in mons[k-j])
            Y.append(len(mons[k])-len(E))
    frame=symmetric_poly(n*p+p*m,D)
    return dict(remaining=Y,frame=frame,full=conv(Y,frame,D))

class Vector:
    def __init__(self,n,p,D):
        self.n=n
        self.p=p
        self.D=D
        self.m=n-2*p
        self.I=range(n)
        self.Q=range(p,n-p)
        self.t=n*n
        self.words={0:[one]}
        for d in range(1,D+1):
            self.words[d]=[cat(w,(j,-1,(k,))) for j in range(1,d+1) for w in self.words[d-j]
                          for k in range((j-1)*self.t,j*self.t)]
        self.degree_count=[len(self.words[k]) for k in range(D+1)]
        check(self.degree_count==[1]+[self.t*(1+self.t)**(k-1) for k in range(1,D+1)])
        self.core,self.raw_stats=self.raw_basis()
        self.abcomm=self.ab_basis()

    def entry(self,d,i,j):
        if d<0:return None
        if d==0:return one if i<self.p and j==self.n-self.p+i else None
        return (d,-1,((d-1)*self.t+i*self.n+j,))

    def scalar(self,d,i,j):
        f={}
        for h in range(d+1):
            for l in self.I:
                a=self.entry(h,i,l);b=self.entry(d-h,l,j)
                if a and b:addto(f,cat(a,b),(-1)**(d-h))
        return f

    def re(self,a,b,i,j,k,l):
        """Coefficient u^(-a) v^(-b), rows i,k and columns j,l in ordinary matrix units."""
        z={}
        def add(r,s,t,w,h,g,c,rev=False):
            A=self.entry(h,r,s);B=self.entry(g,t,w)
            if A and B:addto(z,cat(B,A) if rev else cat(A,B),c)
        # (u^2-v^2)[T1,T2]
        for r,s,sgn in ((a+2,b,1),(a,b+2,-1)):
            add(i,j,k,l,r,s,sgn)
            add(i,j,k,l,r,s,-sgn,True)
        for r,s,sgn in ((a+1,b,1),(a,b+1,-1)):
            # (u+v)(P T1 T2 - T2 T1 P)
            add(k,j,i,l,r,s,1)
            add(i,l,k,j,r,s,-1,True)
            # (u-v)(T1 P T2 - T2 P T1)
            if j==k:
                for h in self.I:add(i,h,h,l,r,s,sgn)
            if i==l:
                for h in self.I:add(h,j,k,h,r,s,-sgn,True)
        if i==j:
            for h in self.I:
                add(k,h,h,l,a,b,1)
                add(h,l,k,h,a,b,-1,True)
        return z

    def raw_basis(self):
        n,D=self.n,self.D
        E={}
        # The bare coefficient span, with an extra shell for cancellations
        # of the leading commutators. Powers with a=-2 or b=-2 vanish.
        shells=[]
        hsum=sha256()
        for h in range(D+2):
            count=0
            low=Counter()
            pv=Counter()
            for a in range(-1,h):
                b=h-2-a
                for i,j,k,l in product(self.I,repeat=4):
                    r=self.re(a,b,i,j,k,l)
                    if r:
                        count+=1
                        test=include(r,E)
                        if test:
                            key,value=test
                            low[key[0]]+=1
                            pv[str(value)]+=1
                            hsum.update(encode([[a,b,i,j,k,l],key,str(value)]).encode('ascii'))
            shells.append(dict(h=h,nonzero=count,pivot_degree=sorted(low.items()),pivot_values=sorted(pv.items())))
        full=len(E)
        eligible={k:v for k,v in E.items() if k[0]<=D}
        dropped=sum(x for h,x in shells[-1]['pivot_degree'] if h<=D)
        for d in range(1,D+1):
            c=self.scalar(d,0,0) if d%2==0 else {}
            for i,j in product(self.I,repeat=2):
                row=self.scalar(d,i,j)
                if i==j:axpy(row,c,-1)
                check(not reduce_row(row,eligible),('product missing',d,i,j))
        return eligible,dict(shells=shells,full_rank=full,retained=len(eligible),
                     extra_shell_low_pivots=dropped,product_rows_reduce_to_zero=True,
                     pivot_minor_sha256=hsum.hexdigest(),echelon_sha256=checksum(eligible))

    def ab_basis(self):
        """Independent homogeneous commutativity and product presentation, before taking radicals."""
        E={}
        for h in range(1,self.D+1):
            c=self.scalar(h,0,0) if h%2==0 else {}
            for i,j in product(self.I,repeat=2):
                row=self.scalar(h,i,j)
                if i==j:axpy(row,c,-1)
                include(row,E)
            for d in range(1,h):
                if d>h-d:break
                for i,j,k,l in product(self.I,repeat=4):
                    x=self.entry(d,i,j);y=self.entry(h-d,k,l)
                    if x<y:include({cat(x,y):1,cat(y,x):-1},E)
        return E

    def extra(self,case):
        rs=[]
        if case=='K':
            for i,j in product(self.Q,repeat=2):
                rs.append({self.entry(1,i,j):1})
        if case in ('z2','theta'):
            rs.append(self.scalar(2,0,0))
        if case=='theta':
            rs.append({self.entry(1,i,i):1 for i in self.Q})
        return rs

    def full(self,base,case):
        e=dict(base)
        for r in self.extra(case):include(r,e)
        return echelon(pad(e,self.D,self.words))

    def ambiguity(self,table,limit=3):
        n=self.n;t=self.t
        @lru_cache(None)
        def key(w):return (sum(i//t+1 for i in w),-len(w),w)
        def irreducible(w):
            return all(key(w[i:j]) not in table for i in range(len(w)) for j in range(i+1,len(w)+1))
        pairs={}
        for k,r in table.items():
            d,ml,w=k
            if d<limit and ml==-2 and irreducible(w[:1]) and irreducible(w[1:]):
                pairs[w]=r
        def norm(row):return reduce_row(row,table)
        def completions(row):
            # stop after single-letter or pair rules. Each replacement strictly lowers the word key.
            z=row.copy()
            rest={}
            while z:
                k=max(z);a=z.pop(k)
                w=k[2]
                for size in (1,2):
                    for i in range(len(w)-size+1):
                        f=key(w[i:i+size])
                        if f in table:
                            axpy(z,flank(key(w[:i]),table[f],key(w[i+size:])), -a)
                            break
                    else:continue
                    break
                else:rest[k]=a
            return rest
        tails=defaultdict(list)
        for a,b in pairs:tails[a].append(b)
        counts=Counter()
        example=None
        for i,j in sorted(pairs):
            for k in tails[j]:
                if key((i,j,k))[0]>limit:continue
                counts['all']+=1
                left=flank(one,pairs[i,j],key((k,)))
                right=flank(key((i,)),pairs[j,k],one)
                diff=plus(left,scale(right,-1))
                if diff:counts['before']+=1
                part=completions(diff)
                if part:
                    counts['after_pairs']+=1
                    if example is None:
                        example=[list((i,j,k)),[[list(z[2]),str(v)] for z,v in sorted(part.items())]]
                check(not norm(diff),'overlap')
                check(not norm(part),'unresolved after completion')
        return dict(through=limit,rule_pairs=len(pairs),overlaps=counts['all'],
                    distinct_before=counts['before'],requiring_longer_rules=counts['after_pairs'],
                    first_extra=example,after_full_rows=0)

    def compare(self,case,ambiguity=True):
        Q=self.full(self.core,case)
        C=self.full(self.abcomm,case)
        # Row-by-row equality of the homogeneous initial spans.
        check(set(Q)==set(C),('pivot discrepancy',case,len(Q),len(C)))
        higher=[]
        for k,r in Q.items():
            top={a:b for a,b in r.items() if a[0]==k[0]}
            check(not reduce_row(plus(top,scale(C[k],-1)),C),('top discrepancy',case,k))
            if any(a[0]<k[0] for a in r):higher.append(k)
        ranks=Counter(k[0] for k in Q)
        dims=[s-ranks[d] for d,s in enumerate(self.degree_count)]
        model=classical_residual(self.n,self.p,self.D,case)
        check(dims==model['full'],(dims,model))
        cert=dict(dimensions=dims,ranks=[ranks[i] for i in range(self.D+1)],residual_check=model,
                  lower_degree_tails=len(higher),quantum_sha256=checksum(Q),classical_sha256=checksum(C),
                  initial_spaces_equal=True)
        if ambiguity and self.D>=3:
            cert['overlap']=self.ambiguity(Q,3)
        if self.m>0 and case=='z2':
            # Deliberately kill the second mode: the new scalar constraint is generally false.
            strict=plus(self.scalar(2,0,0),scale(self.scalar(2,self.p,self.p),-1))
            wrong={k:v for k,v in strict.items() if k[1]==-2}
            nf=reduce_row(wrong,Q)
            check(bool(nf),'truncation control')
            cert['truncate_negative']=[[list(z[2]),str(v)] for z,v in sorted(nf.items())]
        if self.m==2 and self.D>=3:
            cert['mixed']=self.mixed(Q,case)
        return cert

    def mixed(self,Q,case):
        def unit(m,i,j):return {self.entry(m,i,j):1}
        def mul(x,y):
            z={}
            for u,a in x.items():
                for v,b in y.items():addto(z,cat(u,v),a*b)
            return z
        I=list(self.Q)
        def YZ(i,j):return plus(*(mul(unit(1,i,self.n-self.p+a),unit(1,a,j)) for a in range(self.p)))
        def X(i,j):return unit(1,i,j)
        def W(i,j):return plus(unit(2,i,j),scale(YZ(i,j),-1))
        def tr(A):return plus(*(A(i,i) for i in I))
        theta=tr(X)
        # 4d=2 tr(K S_1) - tr K tr S_1
        d4=plus(scale(tr(lambda i,j:plus(*(mul(X(i,k),W(k,j)) for k in I))),2),
                scale(mul(theta,tr(W)),-1))
        for i,j in product(I,repeat=2):
            eq=plus(*(plus(mul(X(i,k),W(k,j)),scale(mul(W(i,k),X(k,j)),-1)) for k in I))
            check(not reduce_row(eq,Q),'matrix commutator')
        t2=mul(theta,theta)
        t3=mul(t2,theta)
        quantities=[('theta',theta),('theta2',t2),('theta3',t3),('d_times_4',d4)]
        if self.D>=4:quantities+=[('theta_d_times_4',mul(theta,d4)),('theta2_trace_S1',mul(t2,tr(W)))]
        data={}
        for title,z in quantities:
            nf=reduce_row(z,Q)
            data[title]=[[list(k[2]),str(v)] for k,v in sorted(nf.items())]
        check(bool(data['d_times_4'])==(case!='K'))
        check(bool(data['theta2'])==(case not in ('K','theta')))
        check(bool(data['theta3'])==(case=='raw'))
        if self.D>=4:check(not data['theta_d_times_4'])
        return data

    def evaluate(self,cases,ambiguity=True):
        return dict(n=self.n,p=self.p,m=self.m,through=self.D,free_columns=self.degree_count,
                    raw=self.raw_stats,cases={s:self.compare(s,ambiguity) for s in cases})

if __name__=='__main__':
    import sys,time
    for code in sys.argv[1:] or ['413']:
        n,p,d=map(int,code[:3])
        tic=time.monotonic()
        A=Vector(n,p,d)
        print(code,A.raw_stats,flush=True)
        for s in (['raw','z2']+(['K'] if A.m else [])+(['theta'] if A.m==2 else [])):
            C=A.compare(s)
            print(s,C['dimensions'],C.get('overlap'),round(time.monotonic()-tic,2),flush=True)

