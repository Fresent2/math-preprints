"""Independent tests of Nilpotent traces in singular reflection algebras.
Exact tensor evaluations in exterior powers of the dual vector module.
Directly apply the dressed matrix, without diagonal/inverse weight recursion.
Check also the trace product in a framed singular scalar ring.
"""
from fractions import Fraction as F
from math import factorial,prod
from itertools import combinations,product
from functools import cache
from pathlib import Path
from coefficients import check,update,digest
import sys,json

# Acts on the auxiliary vector and the indicated tensor factor.
# X_ij=-exterior_i contraction_j. Indices start at zero.
def apply_x(n,k,v):
    out={}
    for (a,states),c in v.items():
        z=states[k]
        if a not in z:continue
        pos=z.index(a)
        w=z[:pos]+z[pos+1:]
        for i in range(n):
            if i in w:continue
            j=sum(t<i for t in w)
            row=w[:j]+(i,)+w[j:]
            update(out,(i,states[:k]+(row,)+states[k+1:]),-c*(-1)**(pos+j))
    return out

def level(n,t):
    for h in combinations(range(n),t):
        for a in range(n):
            f=apply_x(n,0,{(a,(h,)):1})
            check(apply_x(n,0,f)=={i:-(n-t+1)*v for i,v in f.items()},('quadratic',n,t,a,h))

def vacuum(m,p,tensor,sign,u):
    n=m+2*p
    top=tuple(tuple(range(t)) for t,a in tensor)
    diag=[];peak=0
    def op(v,k,inv=False):
        t,a=tensor[k]
        q=F(-1,-u-a-(n-t+1)) if inv else F(1,u-a)
        g=v.copy()
        for i,x in apply_x(n,k,v).items():update(g,i,q*x)
        return g
    for j in range(n):
        v={(j,top):F(1)}
        for k in range(len(tensor)):v=op(v,k,True)
        peak=max(peak,len(v))
        W={}
        for (a,h),x in v.items():
            if a<m:b,c=a,sign[a]
            elif a<m+p:b,c=a+p,-4
            else:b,c=a-p,-1
            update(W,(b,h),x*c)
        for k in reversed(range(len(tensor))):W=op(W,k)
        peak=max(peak,len(W))
        # Check every upper off-block operator on the highest vector.
        for (a,h),x in W.items():
            if min(a,m)<min(j,m):raise ArithmeticError(('upper',n,a,j,h,x))
            if min(a,m)==min(j,m):check(h==top,('weight',a,j,h))
        if j<m:diag.append(W.get((j,top),F(0)))
        else:
            E={key:x for key,x in W.items() if key[0]>=m}
            check(E=={(j+p if j<m+p else j-p,top):F(-4 if j<m+p else -1)},'last block')
    return diag,peak

def case(m,p,tensor,sign,u):
    n=m+2*p
    @cache
    def spec(v):
        s,c=vacuum(m,p,tensor,sign,v)
        return tuple(y-sum(s[i+1:])/F(2*v+n-1-i) for i,y in enumerate(s)),c
    left,peak=spec(u);neg=0;rows=[]
    for i,x in enumerate(left):
        N=n-i-1;rat=1-F(1,(2*u+N)**2)
        def sides(v):
            right,c=spec(v)
            A=x*right[i]
            B=rat*left[i+1]*right[i+1] if i+1<m else F(4)
            return A,B,c
        A,B,c=sides(-u-N)
        check(A==B,('shift',m,i,A,B))
        a,b,_=sides(-u+N)
        neg+=int(a!=b)
        peak=max(peak,c)
        rows.append([str(x),str(A),str(a-b)])
    check(neg>0,('failed negative control',m,tensor,sign))
    return [m,p,list(tensor),list(sign),u,peak,neg,rows]

@cache
def squarefree(v):
    # One line v=(index,...). q_d^2=-2 sum_{l<d} (-1)^(l-d) q_l q_{2d-l}.
    for j,d in enumerate(v[1:]):
        if d==v[j]:
            ans={}
            for l in range(d):
                t=tuple(sorted(v[:j]+v[j+2:]+(l,2*d-l)))
                for w,b in squarefree(t).items():update(ans,w,-2*((-1)**(l+d))*b)
            return ans
    return {v:1}

def tower(m,s):
    # g_i(x)=1+(i+1)x. Use all lower terms of g_i(x)/g_i(-x).
    A={((),)*m:1};n=0;stages=[]
    for d in range(s):
        for j in range(m):
            R={}
            for row,c in A.items():
                for i in range(m):
                    for l in range(d+1):
                        n+=1
                        k=1 if l==d else 2*(i+1)**(d-l)
                        for v,x in squarefree(tuple(sorted(row[i]+(l,)))).items():
                            update(R,row[:i]+(v,)+row[i+1:],x*c*k)
            A=R
        check(A=={(tuple(range(d+1)),)*m:factorial(m)**(d+1)},('trace',m,d))
        stages.append(next(iter(A.values())))
    return [m,s,n,stages]

def run(quick=False):
    tests=[];towers=[]
    for m in range(2,4 if quick else 7):
        p=1 if m%2 or quick else 2
        tensor=((m,2),(m-1,-3),(1,0))
        for t in set(z[0] for z in tensor):level(m+2*p,t)
        signs=product((-2,2),repeat=m) if m<=4 else ([2]*m,[-2]*m,[2*(-1)**i for i in range(m)])
        for sign in signs:tests.append(case(m,p,tensor,sign,43))
    for m in range(2,5 if quick else 8):towers.append(tower(m,3 if quick else 5))
    return dict(field='Q',test_columns='m,p,tensor,sign,u,peak,wrong_shift_count,[[f,norm,wrong_shift_error]]',
                vacuum=tests,tower_columns='m,s,products,leading coefficients by stage',tower=towers)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('vacua',len(A['vacuum']),'towers',len(A['tower']),'digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'vacuum.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf8')

