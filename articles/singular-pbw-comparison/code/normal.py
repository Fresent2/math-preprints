"""Normal-cone checks over Q[q,q^-1] in the full polynomial Weyl algebra.

No finite oscillator matrices are used. All commutators are evaluated
by normal ordering, independently of operator_tests.py. h=a=1, beta=3.
Two signs describe X and the seed J*. Parabolic variables are distinct
from dressing variables. No ordinary Yangian is needed in these tests.
"""
from itertools import product, combinations, combinations_with_replacement
from fractions import Fraction as F
from functools import lru_cache
from math import comb,factorial
from exact import addto,axpy,check,digest,check_same,echelon
import exact

def atom(a=1,e=0,w=(),d=()):
    return {(e,tuple(sorted(w)),tuple(sorted(d))):a} if a else {}

def sm(*xs):
    v={}
    for x in xs:axpy(v,x)
    return v

def sub(x,y):return axpy(dict(x),y,-1)

def scl(x,a=1,e=0):
    return {(i+e,w,d):v*a for (i,w,d),v in x.items() if v and a}

@lru_cache(80000)
def order(dx,wy):
    # partial^dx z^wy = sum_a number_a z^word_a partial^derivative_a
    if not dx or not wy:return ((wy,dx,1),)
    i=dx[-1];z={}
    for w,d,c in order(dx[:-1],wy):
        addto(z,(w,tuple(sorted(d+(i,)))),c)
        if i in w:
            v=list(w);v.remove(i)
            addto(z,(tuple(v),d),w.count(i)*c)
    return tuple((w,d,c) for (w,d),c in z.items())

def mul(x,y):
    if not x or not y:return {}
    z={}
    for (a,w,d),c in x.items():
        for (b,u,v),k in y.items():
            for i,j,t in order(d,u):
                addto(z,(a+b,tuple(sorted(w+i)),tuple(sorted(j+v))),t*c*k)
    return z

def bracket(x,y):return sub(mul(x,y),mul(y,x))

def mat(n,f=None):return [[f(i,j) if f else {} for j in range(n)] for i in range(n)]
def mm(x,y):
    n=len(x)
    return mat(n,lambda i,j:sm(*(mul(x[i][k],y[k][j]) for k in range(n))))
def matdiff(x,y):return mat(len(x),lambda i,j:sub(x[i][j],y[i][j]))
def terms(x):return sum(len(v) for r in x for v in r)
def at0(x):return {k:v for k,v in x.items() if k[0]==0}
def matrix_min(x):return min(k[0] for r in x for v in r for k in v)
def trace(x):return sm(*(r[i] for i,r in enumerate(x)))
def stamp(x):
    return digest([[[(str(k),str(c)) for k,c in sorted(v.items())] for v in r] for r in x])

def seed(p,sx,sj,bad=False,unscaled=False):
    m=len(sx);n=m+2*p
    check(len(sj)==m)
    A=range(p);Q=range(p,p+m);B=range(p+m,n)
    H=mat(n);L=mat(n);U=mat(n);V=mat(n)
    for a,b in zip(A,B):H[a][b]=atom(-1);H[b][a]=atom(-1,2)
    for i in Q:H[i][i]=atom(sx[i-p],1)
    for sig in [1,-1]:
        ends=list(A if sig==1 else B)
        for a,b,t in zip(A,B,ends):
            U[a][t]=atom();U[b][t]=atom(-sig,1)
            V[t][a]=atom(F(1,2));V[t][b]=atom(F(-sig,2),-1)
        pos=ends[:];neg=[]
        for i in Q:
            if sx[i-p]!=sig:continue
            V[i][i]=atom();U[i][i]=atom()
            (pos if sj[i-p]>0 else neg).append(i)
        def wt(i):return int(not unscaled and i in ends)
        def v(u,i):return u*n+i
        d=2*sig
        lam=sm(atom(3),atom(d*(len(neg)-int(bad)),1))
        nu=atom(-3)
        for i,j in product(pos,repeat=2):
            L[i][j]=sm(lam if i==j else {},*(
                atom(d,1+wt(j)-wt(i),[v(u,j)],[v(u,i)]) for u in neg))
        for u,b in product(neg,repeat=2):
            L[u][b]=sm(nu if u==b else {},*(
                atom(-d,1,[v(u,i)],[v(b,i)]) for i in pos))
        for u,i in product(neg,pos):L[u][i]=atom(1,wt(i),[v(u,i)])
        for i,b in product(pos,neg):
            L[i][b]=sm(mul(sub(nu,lam),atom(d,1-wt(i),[],[v(b,i)])),*(
                atom(-d*d,2-wt(i),[v(u,j)],[v(u,i),v(b,j)]) for u,j in product(neg,pos)))
    check(mm(U,V)==mat(n,lambda i,j:atom(int(i==j))))
    return H,mm(mm(U,L),V)

def dressed(p,H,L):
    n=len(H);m=n-2*p;N=n-p
    B=range(N,n);R=range(N)
    def tri(upper,sign):
        M=mat(n,lambda i,j:atom(int(i==j)))
        for a,i in product(B,R):
            var=n*n+a*n+i
            if upper:M[i][a]=atom(sign,0,[],[var])
            else:M[a][i]=atom(sign,0,[var])
        return M
    out=[mat(n) for _ in range(4)]
    for t,Q in enumerate([H,L]):
        M=mm(mm(tri(False,1),Q),tri(False,-1))
        for i,j in product(range(n),repeat=2):
            k=t+1+int(i in B)-int(j in B)
            axpy(out[k][i][j],M[i][j],-1 if j in B else 1)
    return [mm(mm(tri(True,1),Q),tri(True,-1)) for Q in out]

def equation(T):
    # Coefficients of (u^2-v^2)[T_1,T_2] minus the two single crossings
    # and double crossing. Modes are Laurent powers of u^-1 and v^-1.
    n=len(T[0]);rg=range(n)
    total=0
    for i,j,k,l in product(rg,repeat=4):
        res={}
        def put(s,t,v,coef):
            nonlocal total
            if v:
                total+=len(v)
                axpy(res.setdefault((s,t),{}),v,coef)
        for a,U in enumerate(T):
            for b,V in enumerate(T):
                z=bracket(U[i][j],V[k][l])
                put(a-2,b,z,1);put(a,b-2,z,-1)
                z=sub(mul(V[k][j],U[i][l]),mul(U[k][j],V[i][l]))
                put(a-1,b,z,-1);put(a,b-1,z,-1)
                if i==l or k==j:
                    z={}
                    for h in rg:
                        if i==l:axpy(z,mul(V[k][h],U[h][j]))
                        if k==j:axpy(z,mul(U[i][h],V[h][l]),-1)
                    put(a-1,b,z,-1);put(a,b-1,z,1)
                if i==j:
                    for h in rg:
                        put(a,b,mul(V[k][h],U[h][l]),-1)
                        put(a,b,mul(U[k][h],V[h][l]),1)
        for st,r in res.items():
            if r:raise AssertionError(('RE',n,i,j,k,l,st,sorted(r.items())[:3]))
    return total

def case(p,sx,sj,direct=True):
    m=len(sx);n=2*p+m;I=range(n);Q=range(p,m+p)
    H,L=seed(p,sx,sj)
    check(matrix_min(L)>=0)
    check(mm(H,L)==mm(L,H),'seed commutator')
    check(mm(L,L)==mat(n,lambda i,j:atom(9*int(i==j))),'seed square')
    raw=equation([H,L])
    _,wrong=seed(p,sx,sj,bad=True)
    wrong_terms=terms(matdiff(mm(wrong,wrong),mm(L,L)))
    check(wrong_terms>0)
    _,naive=seed(p,sx,sj,unscaled=True)
    floor=matrix_min(naive)
    check(floor<0,'negative control needs a negative sign')
    T=dressed(p,H,L)
    check(T[0]==mat(n,lambda i,j:atom(int(i<p and j==i+p+m))),'pivot')
    for r in range(7):
        for i,j in product(I,repeat=2):
            z={}
            for a,U in enumerate(T):
                if 0<=r-a<4:
                    for k in I:axpy(z,mul(U[i][k],T[r-a][k][j]),(-1)**(r-a))
            e=atom(-1,2) if i==j and r==2 else atom(9) if i==j and r==4 else {}
            check(z==e,('central product',r,i,j))
    J=mat(m);tau={};K=mat(m)
    for i,j in product(Q,repeat=2):
        k=T[1][i][j];K[i-p][j-p]=k
        check(k==H[i][j],'first normal symbol')
        f=T[2][i][j].copy()
        for b in range(p):
            axpy(f,mul(T[1][i][p+m+b],T[1][b][j]),-1)
            z=bracket(T[1][i][p+m+b],T[1][b][j])
            check(z==sub(T[1][b][b] if i==j else {},k),'C')
        check(at0(f)==at0(L[i][j]),'J at q=0')
        J[i-p][j-p]=f
        if i==j:axpy(tau,mul(k,f))
    C=sm(*(T[1][b][p+m+b] for b in range(p)))
    Omega=sm(tau,scl(C,2,2))
    total=wrong_com=0
    for M in T:
        for row in M:
            for entry in row:
                check(not bracket(Omega,entry),'Omega')
                total+=1;wrong_com+=len(bracket(tau,entry))
    check(wrong_com>0)
    dressed_check=equation(T) if direct else None
    result=dict(p=p,m=m,X=list(sx),J_star=list(sj),seed_terms=terms(L),
                seed_sha256=stamp(L),central_checks=total,seed_equation_work=raw,
                wrong_lambda_residual_terms=wrong_terms,unscaled_min_q=floor,
                J_sha256=stamp(J),uncorrected_tau_commutator_terms=wrong_com,
                dressed_equation_work=dressed_check,mode_terms=[terms(v) for v in T])
    return result


def segre():
    # The slice basis has colour = 2*i+j and entry = 2*r+s.
    # Independently construct equations of the two cones and reduce exact rows.
    R=range(2);C=range(4)
    def P(a,i,j):return exact.mono(4*a+2*i+j)
    def pairs(a,b):return {tuple(sorted((a,b))):1}
    def entry(a,b,i,j):
        return sm(*(exact.prod(P(a,i,t),P(b,t,j)) for t in R))
    def sq(a,b):return exact.div(sm(entry(a,b,0,0),entry(a,b,1,1)),2)
    matrels=[];wedge=[]
    for a,b in product(C,repeat=2):
        matrels.extend([entry(a,b,0,1),entry(a,b,1,0),sub(entry(a,b,0,0),entry(a,b,1,1)),
                 sub(sq(a,b),sq(2*(b//2)+a%2,2*(a//2)+b%2))])
    for tran in [0,1]:
        slots={}
        for i,j,r,s in product(R,repeat=4):
            def E(a,b,i,j):
                return P(2*b+a,j,i) if tran else P(2*a+b,i,j)
            key=tuple(sorted((i,j)))+tuple(sorted((r,s)))
            v=sub(exact.prod(E(0,i,0,r),E(1,j,1,s)),exact.prod(E(0,i,1,r),E(1,j,0,s)))
            axpy(slots.setdefault(key,{}),v)
        wedge.extend(slots.values())
    minors=[sub(pairs(a*4+i,b*4+j),pairs(a*4+j,b*4+i))
            for a,b in combinations(C,2) for i,j in combinations(C,2)]
    diagonal=list(minors)
    for a,b in combinations_with_replacement(C,2):
        for i,j in ((0,1),(1,0)):
            diagonal.append(entry(a,b,i,j))
        diagonal.append(sub(entry(a,b,0,0),entry(a,b,1,1)))
    diagonal.append(sub(sq(0,3),sq(1,2)))
    r=check_same(matrels+wedge,diagonal)
    check(r==67)
    # Identity colour: quotient X^2=0. Forgetting the colour symmetry would keep c.
    def specialize(rows):
        z=[]
        for row in rows:
            w={}
            for (a,b),v in row.items():
                if a//4 in (0,3) and b//4 in (0,3):addto(w,tuple(sorted((a%4,b%4))),v)
            z.append(w)
        return z
    r2=check_same(specialize(matrels+wedge),[entry(0,0,i,j) for i,j in product(R,repeat=2)])
    check(r2==4)
    return dict(segre=len(minors),diagonal_rank=r,identity_colour_rank=r2,
                wedge_only=len(echelon(wedge)),products_only=len(echelon(matrels)),
                full_sha256=digest(exact.rows_view(exact.expand(echelon(diagonal,True)))))

def signed_tests(bound):
    # Degree j-t Fourier polynomials at s negative signs among L-t selected single lines.
    rows=[];nblocks=0
    for m in range(1,bound+1):
        for k in range(m//2+1):
            for k2 in range(k+1):
                u=m-2*k
                for L in range(m-k-k2+1):
                    t=max(0,L-u);z=L-t
                    check(t<=k-k2)
                    A=[]
                    for s in range(z+1):
                        # Finite evaluation by polynomial multiplication
                        f=[1]
                        for a in [-1]*s+[1]*(z-s):
                            f=[x+a*y for x,y in zip(f+[0],[0]+f)]
                        A.append({j:factorial(L-j)*factorial(j)*(-2)**t*f[j-t]
                                  for j in range(t,L+1) if f[j-t]})
                    r=len(echelon(A))
                    check(r==z+1)
                    rows.append([m,k,k2,L,t,r])
                    nblocks+=r
    return dict(max_size=bound,columns=nblocks,blocks=rows,sha256=digest(rows))

def top_trace(m):
    # Entries in Q[eps_i]/eps_i^2. Diagonal C^o=theta/m-K.
    def prod(x,y):
        out={}
        for i,a in x.items():
            for j,b in y.items():
                if i&j:continue
                addto(out,i|j,a*b)
        return out
    theta={1<<i:1 for i in range(m)}
    E=[sub(exact.div(theta,m),{1<<i:1}) for i in range(m)]
    powers=[{0:1} for i in E];A={0:1}
    trace_power=[]
    for s in range(1,m+2):
        A=prod(A,theta)
        powers=[prod(z,e) for z,e in zip(powers,E)]
        val=sm(*powers)
        check(val==exact.scale(A,F(1-s,m**(s-1))))
        if s==m:
            check(A=={2**m-1:factorial(m)})
            top=str(val.get(2**m-1,0))
        if s==m+1:check(not A)
        trace_power.append(len(val))
    return dict(m=m,top_commutator_power=top,theta_m=factorial(m),nonzero_counts=trace_power)

def certificate(quick=False):
    choices=[(1,[1,-1],[1,-1],True),
             (1,[1,1,-1],[1,-1,-1],False),
             (2,[1,-1],[-1,-1],False),
             (1,[1,1,-1,-1],[1,-1,1,-1],False)]
    if quick:choices=choices[:1]
    checks=[]
    for p,x,j,re in choices:
        print('  Normal symbols p=',p,'X=',x,'J=',j,flush=True)
        checks.append(case(p,x,j,re))
    return dict(field='Q(q), h=a=1, beta=3, full Weyl normal ordering',parabolic=checks,
                colour=segre(),signed=signed_tests(8),commutator=[top_trace(m) for m in range(1,9)])

if __name__=='__main__':print(digest(certificate()))

