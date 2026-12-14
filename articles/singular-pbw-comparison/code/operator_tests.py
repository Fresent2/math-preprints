"""Polynomial Weyl operators tested on a formal exponential and an independent one-site pivot.

Use P_i = partial_{q_i} on the formal kernel exp(sum q_i lambda_i).
After removing the kernel each derivative acts as partial_{q_i}+lambda_i.
Thus the test uses every coefficient of a polynomial symbol, with no finite
cutoff on the oscillator states. The spectral variables are also polynomial.
"""
from collections import defaultdict,Counter
from itertools import product
from functools import lru_cache
from exact import addto,axpy,check,digest

def sorted_plus(w,x):
    return tuple(sorted((*w,x)))

def apply_var(term,axis,var,sign=1):
    # input monomial exponents: u^(-a),v^(-b), epsilon bit mask, q-word, lambda-word.
    ans={}
    for (a,b,m,q,p),c in term.items():
        if axis=='Q':
            addto(ans,(a,b,m,sorted_plus(q,var),p),sign*c)
        else:
            addto(ans,(a,b,m,q,sorted_plus(p,var)),sign*c)
            if var in q:
                u=list(q);u.remove(var)
                addto(ans,(a,b,m,tuple(u),p),sign*c*q.count(var))
    return ans

def times(term,a=0,b=0,mask=0,c=1):
    return {(i+a,j+b,m|mask,q,p):c*y for (i,j,m,q,p),y in term.items() if not m&mask and c*y}

def plain(c=1):
    return {(0,0,0,(),()):c}

def clean(column):
    return {k:v for k,v in column.items() if v}

class Oscillator:
    def __init__(self,n,ell=1,nil=True,wrong=False):
        self.n=n;self.end=n-1;self.ell=ell;self.nil=nil;self.wrong=wrong
        self.I=range(n)
        self.one=plain()
    def act(self,column,spec,bar=False):
        # T=x^ell L_out ... L_in H (L_in(-x))^{-1} ... (L_out(-x))^{-1}.
        e=self.end
        def shift(v,h,c=1):
            return times(v,a=h if spec==0 else 0,b=h if spec==1 else 0,c=c*(-1 if bar and h%2 else 1))
        def tri(D,h,axis,sign):
            z=defaultdict(dict)
            for i,r in D.items():
                axpy(z[i],r)
                if axis=='P' and i==e:
                    for j in range(e):axpy(z[j],apply_var(r,'P',e*h+j,sign))
                if axis=='Q' and i!=e:
                    axpy(z[e],apply_var(r,'Q',e*h+i,sign))
            return clean(z)
        D=column
        for h in range(self.ell-1,-1,-1):
            D=tri(D,h,'P',-1)
            if e in D:D[e]=shift(D[e],-1,1 if self.wrong else -1)
            D=tri(D,h,'Q',-1)
        R={}
        for i,r in D.items():
            if i==0:
                if not self.nil:R[e]=times(r,c=(-1)**self.ell)
            elif i==e:R[0]=times(r,c=(-1)**self.ell)
            elif self.nil:R[i]=times(r,mask=1<<(i-1))
            else:R[i]=times(r,c=(-1)**i)
        D=clean(R)
        for h in range(self.ell):
            D=tri(D,h,'Q',1)
            if e in D:D[e]=shift(D[e],1)
            D=tri(D,h,'P',1)
        return clean({i:shift(r,self.ell) for i,r in D.items()})
    def lift(self,D,leg):
        columns=defaultdict(dict)
        for (i,j),p in D.items():
            if leg==0:columns[j][i]=p
            else:columns[i][j]=p
        W={}
        for hold,c in columns.items():
            for i,p in self.act(c,leg).items():W[(i,hold) if leg==0 else (hold,i)]=p
        return W
    def bulk(self,D,pm):
        z=defaultdict(dict)
        for (i,j),p in D.items():
            axpy(z[i,j],times(p,a=-1))
            axpy(z[i,j],times(p,b=-1,c=pm))
            axpy(z[j,i],p)
        return clean(z)
    def run(self):
        n=self.n;I=self.I;e=self.end
        tot=0
        polys={}
        for i in I:
            D=self.act({i:self.one},0)
            for j,w in D.items():
                for (a,b,mask,q,p),v in w.items():
                    check(0<=a<=2*self.ell and b==0,'pole')
                    addto(polys.setdefault((a,j,i),{}),(mask,q,p),v)
            if self.wrong:continue
            F=self.act(self.act({i:self.one},0,True),0)
            expected={} if self.nil else {i:times(self.one,a=2*self.ell,c=(-1)**self.ell)}
            check(F==expected,('central product',i))
        obs=0;sample=None
        for i,j in product(I,repeat=2):
            init={(i,j):self.one}
            A=self.bulk(self.lift(self.bulk(self.lift(init,1),1),0),-1)
            B=self.lift(self.bulk(self.lift(self.bulk(init,-1),0),1),1)
            tot+=sum(map(len,A.values()))+sum(map(len,B.values()))
            for k in sorted(set(A)|set(B)):
                p=axpy(dict(A.get(k,{})),B.get(k,{}),-1)
                if p:
                    obs+=len(p)
                    if sample is None:sample=[[i,j],k,min(p),p[min(p)]]
        check(bool(obs)==self.wrong,('RE sign test',n,self.ell,sample))
        counts=Counter()
        for (a,j,i),z in polys.items():counts[a]+=len(z)
        data=dict(n=n,p=1,ell=self.ell,nil=self.nil,wrong_bar=self.wrong,
                  coefficient_terms=sorted(counts.items()),left_plus_right=tot,
                  residual_terms=obs,first_residual=sample)
        if self.wrong:return data
        check({(i,j):w for (a,i,j),w in polys.items() if a==0}=={(0,e):{(0,(),()):1}})
        for i,j in product(range(1,e),repeat=2):
            expected={}
            if i==j and self.ell==1:
                expected={(1<<(i-1),(),()):1} if self.nil else {(0,(),()):(-1)**i}
            check(polys.get((1,i,j),{})==expected,('first residual',i,j))
        data.update(G_and_K=True,unitarity=True,
                    symbol_sha256=digest([[k,sorted(w.items())] for k,w in sorted(polys.items())]))
        if self.ell==1 and self.nil:
            # Compute the complete trace polynomial and powers via differential action, not numerical eigenvalues.
            tr={}
            for i in range(1,e):
                p=polys[1,i,i]
                for (mask,q,u),v in p.items():
                    check(not q and not u)
                    addto(tr,mask,v)
            V={0:1};powers=[]
            for h in range(1,n):
                W={}
                for i,z in V.items():
                    for j,c in tr.items():
                        if not i&j:addto(W,i|j,z*c)
                V=W
                powers.append(sorted(V.items()))
                check(bool(V)==(h<=n-2),'trace index')
            data['trace_powers']=powers
        return data

def pivot_control(n,p,u=5,v=9):
    # Exact one-site RTT evaluation. Matrix operations in End(C^n) for each quantum entry.
    from sympy import eye,zeros,kronecker_product as tensor
    m=n-2*p
    def flip(n):
        f=zeros(n*n)
        for i,j in product(range(n),repeat=2):f[n*i+j,n*j+i]=1
        return f
    G=zeros(n)
    for i in range(p):G[i,n-p+i]=1
    P=flip(n)
    def full(t):
        E=t*eye(n*n)+P
        return E*tensor(t*G+eye(n),eye(n))*E
    @lru_cache(None)
    def residual(t):
        T=full(t)
        A=list(range(p*n))
        Q=list(range(p*n,(n-p)*n))
        B=list(range((n-p)*n,n*n))
        D=T.extract(Q,Q)-T.extract(Q,B)*T.extract(A,B).inv()*T.extract(A,Q)
        return t*D
    def re(A,B,h):
        W=tensor(flip(h),eye(n))
        T2=tensor(eye(h),B)
        T1=W*tensor(eye(h),A)*W
        R=(u-v)*eye(h*h*n)+W
        S=(u+v)*eye(h*h*n)+W
        return R*T1*S*T2-T2*S*T1*R
    check(re(full(u),full(v),n).is_zero_matrix)
    check(re(residual(u),residual(v),m).is_zero_matrix)
    bad=re(residual(u+1),residual(v+1),m)
    check(bad.is_zero_matrix is False,'extra shift not detected')
    terms=[(i,j,str(bad[i,j])) for i,j in product(range(bad.rows),repeat=2) if bad[i,j]]
    return dict(n=n,p=p,uv=[u,v],initial_RE=0,schur_RE=0,wrong_shift_nonzero=len(terms),
                wrong_shift_first=terms[0],wrong_shift_sha256=digest(terms))

def extra_tests(quick=False):
    return dict(oscillator=[Oscillator(*k).run() for k in
        [(4,1,True),(4,1,True,True)]+([] if quick else [(4,1,False),(5,1,True),(4,2,True)])],
        one_site=[pivot_control(*k) for k in ([(4,1)] if quick else [(4,1),(5,1),(6,2)])])

if __name__=='__main__':
    import time
    for k in [(4,1,True),(4,1,True,True),(4,1,False),(5,1,True),(4,2,True)]:
        t=time.monotonic()
        print(k,Oscillator(*k).run(),time.monotonic()-t,flush=True)
    for k in [(4,1),(5,1),(6,2)]:print(pivot_control(*k),flush=True)

