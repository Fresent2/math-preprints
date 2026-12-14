"""All elementary divisors of the primitive outer exchange from one GT module.
No colour tensor product is formed. The polynomial variable x is 2v.
"""
from functools import lru_cache
from collections import Counter,defaultdict
from itertools import accumulate
import sympy as s
from sympy.matrices.normalforms import smith_normal_form
from check_gt import gt,patterns
from arcs import threshold,orders
from cup_weights import dimension
x=s.Symbol('x')

def dominant(z):return all(a>=b for a,b in zip(z,z[1:]))
def lower(t,z):return sum(t)==sum(z) and all(i>=j for i,j in zip(accumulate(t),accumulate(z)))

def simple(y,i,sign=1):return y[:i]+(y[i]+sign,y[i+1]-sign)+y[i+2:]

def gram(t):
    @lru_cache(None)
    def entry(a,b):
        if not a:return 1
        i=a[0];m=t[i]-t[i+1];val=0
        for l in reversed(range(len(b))):
            j=b[l]
            if i==j:
                if m:val+=m*entry(a[1:],b[:l]+b[l+1:])
                m-=2
            elif abs(i-j)==1:m+=1
        return val
    @lru_cache(None)
    def words(z):
        if t==z:return ((),)
        if not lower(t,z):return ()
        a=tuple((j,)+w for j in range(len(t)-1) for w in words(simple(z,j)))
        if not a:return ()
        G=s.Matrix([[entry(v,w) for w in a] for v in a])
        return tuple(a[i] for i in G.rref()[1])
    def inverse(z):
        a=words(z)
        if not a:return (),None
        return a,s.Matrix([[entry(v,w) for w in a] for v in a]).inv()
    return inverse

def blocks(alpha,beta):
    r=len(alpha)
    assert len(beta)==r and r>0 and dominant(alpha) and dominant(beta) and min(alpha+beta)>=0
    E,W=gt(r,beta)
    table=list(patterns(beta))
    pos=defaultdict(list);H=[]
    for j,a in enumerate(W):
        z=tuple(b+c for b,c in zip(a,alpha))
        pos[z].append(j)
        H.append(s.Poly(s.prod(x+col-i+table[j][h-1][i-1]
             for h in range(1,r+1) for col in range((alpha+(0,))[h]+1,alpha[h-1]+1)
             for i in range(1,h+1)),x,domain=s.QQ))
    common=s.gcd_list([p.as_expr() for p in H],x)
    H=[p.exquo(s.Poly(common,x)).as_expr() for p in H]
    @lru_cache(None)
    def transfer(y,w,adj):
        if not w:return s.eye(len(pos[y]))
        z=y
        for j in w:z=simple(z,j,-1)
        if z not in pos:return s.zeros(len(pos[y]),0) if adj else s.zeros(0,len(pos[y]))
        i=w[0];q=simple(z,i)
        if adj:
            A=s.Matrix(len(pos[q]),len(pos[z]),lambda a,b:E[i,i+1].get((pos[q][a],pos[z][b]),0))
            return transfer(y,w[1:],True)*A
        A=s.Matrix(len(pos[z]),len(pos[q]),lambda a,b:E[i+1,i].get((pos[z][a],pos[q][b]),0))
        return A*transfer(y,w[1:],False)
    result={};forms={}
    for z in sorted([z for z in pos if dominant(z)],reverse=True):
        A=s.diag(*[H[i] for i in pos[z]])
        for y,B in result.items():
            if not lower(y,z):continue
            words,G=forms[y](z)
            for a,w in enumerate(words):
                F=transfer(y,w,False)
                for b,v in enumerate(words):
                    if G[a,b]:A-=G[a,b]*F*B*transfer(y,v,True)
        A=A.applyfunc(s.expand)
        if A.is_zero_matrix is not True:
            result[z]=A
            forms[z]=gram(z)
    return common,result

def compute(alpha,beta):
    common,data=blocks(alpha,beta)
    d=dimension(alpha)*dimension(beta)
    runs=[];vals=defaultdict(Counter);full=0;degree=0
    for t,M in data.items():
        p=dimension(t)
        D=smith_normal_form(M,domain=s.QQ.poly_ring(x))
        terms=[]
        for i in range(D.rows):
            if D[i,i]==0:continue
            f=s.Poly(D[i,i],x).monic()
            terms.append(str(s.factor(f.as_expr())))
            roots=s.roots(f.as_expr(),x)
            assert sum(roots.values())==f.degree()
            for a,k in roots.items():
                assert a.is_integer
                vals[int(-a)][int(k)]+=p
        full+=len(terms)*p
        degree=max(degree,max(s.Poly(a,x).degree() for a in M if a))
        runs.append(dict(highest=t,dimension=p,copies=len(terms),monic=terms,
                         compressed=[[str(s.factor(e)) for e in row] for row in M.tolist()]))
    assert full==d
    assert degree==sum(alpha)+sum(beta)-sum(u+i+1 for i,u in enumerate(threshold(alpha,beta)))
    expected={i:orders(alpha,beta,i) for i in range(-2*len(alpha),alpha[0]+beta[0]+2) if orders(alpha,beta,i)}
    assert expected=={k:max(v) for k,v in vals.items()},(alpha,beta,expected,vals)
    return dict(alpha=alpha,beta=beta,variable='x=2v, order keys u=-x',dimension=d,degree=degree,
        removed=str(s.factor(common)),components=runs,drops={i:dict(rank=d-sum(v.values()),exponents=dict(v)) for i,v in vals.items()})
if __name__=='__main__':
    import sys,json
    arg=tuple(map(int,sys.argv[1:]));r=len(arg)//2
    print(json.dumps(compute(arg[:r],arg[r:]),indent=2))

