"""Independent exterior tests by the literal two ordered operator paths.

A sparse polynomial has basis 0=unit. Basis multiplication in each small
commutative Artin algebra is supplied explicitly. No eliminated equations,
Casimir identity or exterior program are imported here.
"""
from itertools import combinations, product
from math import factorial
from collections import defaultdict,Counter
from exact import addto,axpy,check,digest

O={0:1}

def squarefree(i,j):
    return (i|j,int(not i&j))

def truncate(i,j):
    return i+j,int(i+j<=2)

def socle(i,j):
    if i*j==0:return i+j,1
    return 5,{(1,4):1,(2,3):-1}.get(tuple(sorted((i,j))),0)

def plus(*terms):
    p={}
    for term in terms:axpy(p,term)
    return p

def times(p,q,law):
    w={}
    for i,x in p.items():
        for j,y in q.items():
            k,t=law(i,j)
            addto(w,k,t*x*y)
    return w

def orient(x):
    if len(set(x))!=len(x):return 0
    return (-1)**sum(x[i]>x[j] for i,j in combinations(range(len(x)),2))

def put(M,left,right,val):
    if not val:return
    left=tuple(left);right=tuple(right)
    a=tuple(sorted(left));b=tuple(sorted(right))
    axpy(M.setdefault((a,b),{}),val,orient(left)*orient(right))

def direct(n,h):
    # h vector pairs and n-2h independent diagonal nilpotents.
    J={n-h+i:(i,O) for i in range(1,h+1)}
    J.update({h+i:(h+i,{1<<(i-1):1}) for i in range(1,n-2*h+1)})
    M={}
    for i,j in combinations(sorted(J),2):
        put(M,(J[i][0],J[j][0]),(i,j),times(J[i][1],J[j][1],squarefree))
    return M

def det5():
    M={}
    put(M,(1,2),(4,5),O)
    put(M,(1,3),(4,3),{1:1})
    put(M,(2,3),(5,3),{1:1})
    return M

def node6(c,d):
    M={}
    put(M,(1,2),(4,5),O)
    put(M,(1,3),(4,6),O)
    put(M,(2,3),(5,6),d)
    put(M,(1,6),(4,3),c)
    put(M,(1,5),(4,2),c)
    return M

def mixed9(sgn):
    # Q contains a=3, b=9 and residual coordinates 4,5,6.
    M={}
    put(M,(1,2),(7,8),O)
    put(M,(1,3),(7,9),O)
    put(M,(1,4),(7,6),{3:1})
    put(M,(1,5),(7,6),{4:1})
    put(M,(1,4),(8,9),{1:1})
    put(M,(1,5),(8,9),{2:sgn})
    return M

def evaluate(n,M,law,label,negative=False):
    W=list(combinations(range(1,n+1),2))
    index={w:i for i,w in enumerate(W)}
    images=defaultdict(list)
    for (a,b),u in M.items():
        if u:images[index[b]].append((index[a],u))
    # R(s)=s(s+2)+ (s+2)P -sC, C from the signs of the two oriented lists.
    R=defaultdict(list)
    C=defaultdict(dict)
    for i,j in product(range(len(W)),repeat=2):
        base=orient(W[i]+W[j])
        if base:
            allfour=set(W[i]+W[j])
            for a in combinations(sorted(allfour),2):
                b=tuple(sorted(allfour-set(a)))
                C[i,j][index[a],index[b]]=base*orient(a+b)
        parts=({(j,i):2},{(j,i):1},{(i,j):1})
        addto(parts[1],(i,j),2)
        axpy(parts[1],C[i,j],-1)
        for h,F in enumerate(parts):
            for (a,b),v in F.items():R[i,j].append((h,a,b,v))
    bad_count=Counter()
    first=None
    terms=0
    for i,j in product(range(len(W)),repeat=2):
        r=defaultdict(dict)
        for jb,z in images[j]:
            for hy,k,l,y in R[i,jb]:
                for ka,u in images[k]:
                    f=times(u,z,law)
                    if not f:continue
                    for hx,a,b,x in R[ka,l]:
                        axpy(r[hx,hy,a,b],f,x*y)
                        terms+=1
        for hx,k,l,x in R[i,j]:
            for ka,z in images[k]:
                for hy,a,b,y in R[ka,l]:
                    for jb,u in images[b]:
                        f=times(u,z,law)
                        if not f:continue
                        axpy(r[hx,hy,a,jb],f,-x*y)
                        terms+=1
        for (hx,hy,a,b),f in sorted(r.items()):
            if f:
                if first is None:first=[hx,hy,W[i],W[j],W[a],W[b],sorted(f.items())]
                bad_count.update(f.keys())
    check(bool(bad_count)==negative,(label,first))
    tr={};tr2={};ctr={}
    for i,j in product(range(len(W)),repeat=2):
        if i==j:axpy(tr,M.get((W[i],W[i]),{}))
        for a,x in images[i]:
            for b,y in images[j]:
                f=times(x,y,law)
                if (a,b)==(j,i):axpy(tr2,f)
                axpy(ctr,f,C[a,b].get((i,j),0))
    inv={}
    for r,k in ((ctr,n-1),(times(tr,tr,law),3-n),(tr2,(n-3)*(n-1))):axpy(inv,r,k)
    info=dict(test=label,N=n,nonzero_K_terms=len(M),contributions=terms,
         coefficients=9*len(W)**4,obstruction_by_basis=sorted(bad_count.items()),
         first_obstruction=first,trace=sorted(tr.items()),trace_square_matrix=sorted(tr2.items()),
         C_trace=sorted(ctr.items()),old_quadratic=sorted(inv.items()))
    return info,tr,inv

def exterior_tests(quick=False):
    T=[]
    for n,M,law,name,bad in [
        (5,det5(),truncate,'S1 determinant tangent',True),
        (6,node6({1:1},{}),truncate,'S2 flag axis',False),
        (6,node6({},{1:1}),truncate,'S2 direct axis',False),
        (6,node6({1:1},{1:1}),truncate,'S2 sum of axes',True),
        (9,mixed9(1),socle,'S2 alternating mixed socle',False),
        (9,mixed9(-1),socle,'S2 bad sign mixed socle',True)]:
        z,_,_=evaluate(n,M,law,name,bad)
        if bad:check(z['obstruction_by_basis'][0][0]==(2 if n<9 else 5))
        T.append(z)
    for n,h in [(6,2),(8,3),(8,2)]+([] if quick else [(10,3),(12,2)]):
        M=direct(n,h)
        z,tr,f=evaluate(n,M,squarefree,'exterior square with diagonal nilpotents')
        k=n-2*h
        theta={1<<i:1 for i in range(k)}
        t2=times(theta,theta,squarefree)
        t4=times(t2,t2,squarefree)
        check(tr=={i:a//2 for i,a in t2.items()})
        check(f=={i:a//2 for i,a in t4.items()})
        w=O
        pows=[]
        for j in range(1,k//4+2):
            w=times(w,f,squarefree)
            check(bool(w)==(j*4<=k))
            pows.append(sorted(w.items()))
        top=O
        for j in range(k):top=times(top,theta,squarefree)
        check(top=={(1<<k)-1:factorial(k)})
        z.update(vector_rank=h,residual=k,trace_X_top=sorted(top.items()),quadratic_powers=pows)
        T.append(z)
    # Global degree-two certificate. Each term has one diagonal coordinate.
    # Sum of the square units is identity; the two middle compressions sum to the same flip.
    global_test=[]
    for n in range(5,10):
        W=list(combinations(range(1,n+1),2))
        D=len(W)
        applies=0
        for x,y in product(W,repeat=2):
            z=orient(x+y)
            if not z:continue
            # C(x,y) contains flip with sign + and no other term of the form (y,b) or (b,x).
            ss=set(x+y)
            left={};right={}
            for a in combinations(sorted(ss),2):
                b=tuple(sorted(ss-set(a)))
                coef=orient(a+b)*z
                if a==y:left[a,b]=coef
                if b==x:right[a,b]=coef
            check(left==right=={(y,x):1})
            applies+=1
        val=D*((3-n)+(n-3)*(n-1))
        check(val==D*(n-2)*(n-3) and val)
        global_test.append([n,D,applies,val])
    return dict(paths=T,global_diagonal_functional=global_test)

if __name__=='__main__':
    for x in exterior_tests()['paths']:
        print(x['test'],x['N'],x['contributions'],x['obstruction_by_basis'],x['old_quadratic'][:1])

