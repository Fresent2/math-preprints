"""Exact checks and decision tools for Local realizability of dimension-two scalar data.

No floating point. Main API: region(q,r2) takes rational q and rational r squared.
Use python verify_local.py --help for the command-line interface.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import combinations_with_replacement,product
from math import comb,factorial,prod
import argparse,json


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise RuntimeError('negative control accepted')


def sign(a):
    return int(a>0)-int(a<0)


@dataclass(frozen=True)
class Q2:
    """a + b sqrt(d), with no assumption that d is nonsquare."""
    a:F
    b:F
    d:F
    def __post_init__(self):
        require(self.d>=0,'real radical required')
        for key in ('a','b','d'):
            object.__setattr__(self,key,F(getattr(self,key)))
    def lift(self,x):
        if isinstance(x,Q2):
            require(self.d==x.d,'different radicands')
            return x
        return Q2(x,0,self.d)
    def __add__(self,x):
        x=self.lift(x)
        return Q2(self.a+x.a,self.b+x.b,self.d)
    __radd__=__add__
    def __neg__(self):
        return Q2(-self.a,-self.b,self.d)
    def __sub__(self,x):
        return self+(-x)
    def __rsub__(self,x):
        return (-self)+x
    def __mul__(self,x):
        if not isinstance(x,Q2):
            return Q2(self.a*x,self.b*x,self.d)
        x=self.lift(x)
        return Q2(self.a*x.a+self.b*x.b*self.d,self.a*x.b+self.b*x.a,self.d)
    __rmul__=__mul__
    def __truediv__(self,x):
        return self*F(1,x)
    def cube(self):
        return self*self*self
    def sign(self):
        sa,sb=sign(self.a),sign(self.b)*sign(self.d)
        if not sa:
            return sb
        if not sb or sa==sb:
            return sa
        return sa*sign(self.a**2-self.d*self.b**2)


def endpoint(q,s,j,branch=1):
    """s entries in two groups, j squared entries x and s-j squared entries y."""
    require(0<j<s and s*q>=1 and branch in (-1,1),'bad pair')
    x=Q2(1,branch,(s-j)*(s*q-1)/j)/s
    y=(1-j*x)/(s-j)
    require(x.sign()>=0 and y.sign()>=0,'negative squared entry')
    require((j*x*x+(s-j)*y*y-q).sign()==0,'fourth power')
    return x,y


def compare(r2,c,d,pair,absval=False):
    """Sign of sqrt(r2) minus c*x**(3/2)+d*y**(3/2), optional magnitude."""
    x,y=pair
    a,b=c*c*x.cube(),d*d*y.cube()
    sa,sb=sign(c)*a.sign(),sign(d)*b.sign()
    sr=(sa or sb) if sa*sb>=0 else sa*(a-b).sign()
    if not sr:
        return sign(r2)
    if sr<0 and not absval:
        return 1
    z=r2-a-b
    sz,st=z.sign(),sign(c*d)*a.sign()*b.sign()
    if not st:
        return sz
    if sz!=st:
        return -st
    return st*(z*z-4*a*b).sign()


def rat(q):
    require(isinstance(q,(int,F,str)) and not isinstance(q,bool),
            'use exact strings, Fractions or integers')
    return F(q)


def region(q,r2):
    """Membership at four points, in local completions, and at each generated c.

    c_first is the first possible c. c_last=None denotes no upper bound when
    c_first is finite. If c_first=None, no finite stress completion exists.
    """
    q,r2=rat(q),rat(r2)
    require(r2>=0,'r squared must be nonnegative')
    ans={'q':str(q),'r2':str(r2),'four':0<=r2<=q<=1,
         'local':False,'unique_spin_two':False,
         'c_first':None,'c_last':None}
    if not ans['four']:
        return ans
    if q==0:
        ans['local']=True
        return ans
    n=int(1//q)
    N=n+int(n*q<1)
    xy=endpoint(q,n+1,n)
    hi=compare(r2,n,1,xy)
    lo=sign(r2) if q<=F(1,2) else compare(r2,1,-1,xy)
    if hi>0 or lo<0:
        return ans
    ans['local']=True
    ans['unique_spin_two']=r2==q
    extra=(hi<0 and (lo>0 or q<F(1,2)))
    if q*N==1:
        one=any((2*j-N)**2==r2*N**3 for j in range(N+1))
    elif N==2:
        one=(hi==0 or lo==0)
    else:
        one=(compare(r2,1,N-1,endpoint(q,N,1))>=0)
        for j in range(1,N):
            l=compare(r2,j,j-N,endpoint(q,N,j,-1))
            u=compare(r2,j,j-N,endpoint(q,N,j))
            if u<=0<=l:
                one=True
                break
    require(one or extra,'no size for admissible pair')
    ans['c_first']=N if one else N+1
    if not extra:
        ans['c_last']=N
    return ans


def allowed(ans,k):
    return (ans['c_first'] is not None and k>=ans['c_first']
        and (ans['c_last'] is None or k<=ans['c_last']))


def block_tests(J=32):
    """Independent triangular Taylor inversion, including the antisymmetric product."""
    def inv(kind):
        # kind is (a,b) for z^a/(1-z)^b. Constant terms are not present.
        a,b=kind
        coefficients=[]
        for k in range(1,J+2):
            c=F(k==a) if not b else F(comb(k-a+b-1,b-1) if k>=a else 0)
            for h,w in enumerate(coefficients,1):
                s=k-h
                c-=w*F(comb(h+s-1,s)**2,comb(2*h+s-1,s))
            coefficients.append(c)
        return coefficients
    z,v,j2,w2,d,e=map(inv,[(1,0),(1,1),(2,0),(2,2),(1,2),(2,1)])
    def wedge(x,y,m,n):
        return x[m]*y[n]-x[n]*y[m]
    pairs=0
    for m in range(J+1):
        cm=comb(2*m,m)
        require((z[m]+v[m])*cm==1+(-1)**m,'twist two')
        for n in range(m):
            scale=cm*comb(2*n,n)
            wick=scale*(wedge(j2,z,m,n)+wedge(w2,d,m,n))
            cross=scale*wedge(e,v,m,n)
            p=1-(-1)**(m-n)
            require(wick==p*(m*(m+1)-n*(n+1)),'Wick')
            require(cross==p*(-1)**n,'cycle')
            pairs+=1
    return dict(max_index=J,one_variable_degree=J+1,wedges=pairs)



def elementary(M):
    """Coefficients of e_j(1/3-D) for powers 1/(4^i-1), i>=2."""
    base=[F(1)]
    for j in range(1,M+1):
        base.append(base[-1]/(4**j-1))
        require(j*base[j]==sum((-1)**(k-1)*base[j-k]/(4**k-1)
                               for k in range(1,j+1)),'Newton sums')
    ee=[[base[j-k]*F((-1)**k,factorial(k)) for k in range(j+1)]
        for j in range(M+1)]
    for j in range(1,M+1):
        require([k*ee[j][k] for k in range(1,j+1)]==[-c for c in ee[j-1]],
                'e derivative')
    return ee


def scalar_eval(coeff,x):
    val=F(0)
    for a in reversed(coeff):
        val=a+x*val
    return val


def isolate(M,negative=False,bits=64,move=0):
    """A real-root certificate for the c=M-1 nodes, in units of sqrt(15).

    First isolate a root of e_M(1/3-D). Over the *whole* closed interval
    certify real-root brackets and disjointness for the remaining polynomial.
    All interval endpoints and every intermediate operation are exact.
    """
    require(M>=4 and bits>=8,'range')
    K=M-1
    ee=elementary(M)
    scale=4**M
    a,b=(8,10) if negative else (1,2)
    lo,hi=F(a,scale),F(b,scale)
    def f(x):return scalar_eval(ee[M],x)
    left=sign(f(lo))
    require(left*sign(f(hi))==-1,'initial interval')
    for k in range(bits):
        mid=(lo+hi)/2
        side=sign(f(mid))
        if not side:
            lo=hi=mid
            break
        if side==left:
            lo=mid
        else:
            hi=mid
    lo+=F(move,scale)
    hi+=F(move,scale)
    require(f(lo)*f(hi)<=0,'e_M must bracket zero')
    lowpowers=[lo**j for j in range(K+1)]
    highpowers=[hi**j for j in range(K+1)]
    def range_j(j):
        terms=[(c*(-1)**j*lowpowers[k],c*(-1)**j*highpowers[k])
               for k,c in enumerate(ee[j])]
        return sum(min(t) for t in terms),sum(max(t) for t in terms)
    intervals=[range_j(j) for j in range(K+1)]
    def node_sign(x):
        mn=mx=F(0)
        for l,h in intervals:
            mn,mx=min(mn*x,mx*x)+l,max(mn*x,mx*x)+h
        require(mn*mx>0,'uncertain characteristic sign')
        return sign(mn)
    require(intervals[K][0]*intervals[K][1]>0,'derivative excludes zero')
    roots=[]
    for i in range(1,K+1):
        r=F(1,4**i)
        bounds=(-2*r,-r/40) if i==K and negative else (3*r/4,5*r/4)
        l,h=bounds
        require(l<h and l*h>0,'zero node')
        require(node_sign(l)*node_sign(h)==-1,'real root missing')
        if roots:
            require(h<roots[-1][0],'root overlap')
        roots.append(bounds)
    require(sum(h<0 for l,h in roots)==int(negative),'negative count')
    # Degree K and K disjoint strict sign brackets force simplicity.
    return dict(order=M,c=K,negative=int(negative),bisect=bits,
                displacement_scaled_4M=[str(scale*lo),str(scale*hi)],
                root_intervals_without_sqrt15=[[str(l),str(h)] for l,h in roots])


def decision_tests():
    rows=[
        (0,0,True,True,None,None),
        ('3/4',0,True,False,None,None),
        ('3/4','3/4',True,False,None,None),
        ('3/4','9/10',False,False,None,None),
        ('3/4','5/8',True,True,3,None),
        ('1/2',0,True,True,2,2),
        ('1/2','1/2',True,True,2,2),
        ('1/3',0,True,True,4,None),
        ('1/3','1/27',True,True,3,None),
        ('1/4',0,True,True,4,None),
        ('1/4','1/4',True,True,4,4),
        ('15/17','125/147',True,True,3,None),
        ('5/9','1/3',True,True,3,None),
        (1,1,True,True,1,1),
        (1,0,True,False,None,None),
        (2,1,False,False,None,None)]
    details=[]
    for q,r2,a,b,first,last in rows:
        z=region(q,r2)
        require((z['four'],z['local'],z['c_first'],z['c_last'])==(a,b,first,last),
                f'classification {q},{r2}: {z}')
        details.append(z)
    n=0
    for size in range(1,9):
        for v in combinations_with_replacement((1,2,3),size):
            p2=sum(i**2 for i in v)
            q=F(sum(i**4 for i in v),p2**2)
            cubics={abs(sum(i**3*s for i,s in zip(v,sgns)))
                    for sgns in product((-1,1),repeat=size)}
            for v3 in cubics:
                r2=F(v3**2,p2**3)
                z=region(q,r2)
                require(allowed(z,size),f'list size {size}: {z}')
                require(z['unique_spin_two']==(len(set(v))==1 and v3==sum(i**3 for i in v)),
                        'unique group')
                n+=1
    # Continuation bounds used at all M.
    ratio=F(5,12)
    bound=1/(1-ratio/(1-ratio))
    require(bound==F(7,2) and bound/(2*F(3,4)*15)==F(7,45)<F(1,4),'barrier')
    reject(region,0.5,'1/4')
    reject(region,'1/3','-1/4')
    reject(endpoint,F(19,20),4,3)
    reject(isolate,4,False,16,3)
    reject(isolate,4,True,16,3)
    return dict(known_lists=n,examples=details,negative_controls=5)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pair',nargs=2,metavar=('q','r_squared'),help='exact membership only')
    cli.add_argument('--order',type=int,help='isolate both algebraic branches for this order')
    cli.add_argument('--json',action='store_true',help='print structured checks')
    args=cli.parse_args()
    if args.pair is not None:
        result=region(*args.pair)
    elif args.order is not None:
        result=[isolate(args.order,s) for s in (False,True)]
    else:
        result={'test':'signed classification and local escape',
                'arithmetic':'exact rational and integer', 'blocks':block_tests(),
                'decisions':decision_tests(),
                'branches':[isolate(m,s) for m in (4,5,6,8,10,16,24,32)
                            for s in (False,True)]}
        result['status']='PASS'
    if args.json or args.pair or args.order:
        print(json.dumps(result,indent=2))
    else:
        print('PASS',result['blocks'],result['decisions']['known_lists'],
              'lists;',len(result['branches']),'isolated algebraic branches')

