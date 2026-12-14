"""Exact, standard-library Bernstein proof with no spin-two isolation.
All coefficients are rational or quadratic algebraic numbers.
"""
from fractions import Fraction as Q
from dataclasses import dataclass
from math import comb
from functools import cache
from itertools import product


def check(value,msg):
    if not value:
        raise ValueError(msg)


@dataclass(frozen=True)
class K:
    a: Q
    b: Q=Q(0)

    def __add__(x,y):
        y=y if isinstance(y,K) else K(y)
        return K(x.a+y.a,x.b+y.b)
    __radd__=__add__

    def __neg__(x):
        return K(-x.a,-x.b)

    def __sub__(x,y):
        return x+(-y)

    def __rsub__(x,y):
        return y+(-x)

    def __mul__(x,y):
        y=y if isinstance(y,K) else K(y)
        return K(x.a*y.a+2*x.b*y.b,x.a*y.b+x.b*y.a)
    __rmul__=__mul__

    def positive(x):
        if x.a>=0:
            return (x.b>=0 and x.a+x.b>0) or (x.b<0 and x.a*x.a>2*x.b*x.b)
        return x.b>0 and 2*x.b*x.b>x.a*x.a


rt=K(Q(0),Q(1))
rho2=K(Q(17),Q(-12))
L=Q(21,8)
POS=tuple(map(Q,('-1537.1693','3136.7791','-2752.6936','1072.4625','739.4544','353.7364','168.0247')))
NEG=tuple(map(Q,('-8.897','6.524','.959','2.310','-7.76')))


@cache
def inverse(n):
    """Inverse of Bernstein evaluation at i/(n+1), i=0,...,n."""
    M=[]
    for i in range(n+1):
        x=Q(i,n+1)
        M.append([comb(n,k)*x**k*(1-x)**(n-k) for k in range(n+1)]
                 +[Q(k==i) for k in range(n+1)])
    for i in range(n+1):
        scale=M[i][i]
        check(scale!=0,'singular collocation')
        M[i]=[x/scale for x in M[i]]
        for j in range(n+1):
            if i!=j:
                h=M[j][i]
                M[j]=[v-h*u for v,u in zip(M[j],M[i])]
    return [row[n+1:] for row in M]


def multiply(A,B):
    return [[sum((x*y for x,y in zip(row,col)),K(Q(0))) for col in zip(*B)] for row in A]


def transpose(A):
    return list(map(list,zip(*A)))


def coefficients(fn,d,e):
    V=[[fn(Q(i,d+1),Q(j,e+1)) for j in range(e+1)] for i in range(d+1)]
    return multiply(multiply(inverse(d),V),transpose(inverse(e)))


def splitrow(v):
    first,last=[],[]
    while v:
        first.append(v[0])
        last.append(v[-1])
        v=[(x+y)*Q(1,2) for x,y in zip(v,v[1:])]
    return first,last[::-1]


def prove(M,depth=0,path=''):
    if all(x.positive() for row in M for x in row):
        return 1,depth
    check(depth<32,'Bernstein depth exceeded at '+path)
    check(all(M[i][j].positive() for i,j in product((0,-1),repeat=2)),
          'nonpositive corner at '+path)
    swap=(len(M)>1 and (depth%2==0 or len(M[0])==1))
    rows=transpose(M) if swap else M
    data=list(zip(*(splitrow(r) for r in rows)))
    left,right=[prove(transpose(T) if swap else T,depth+1,path+str(i))
                for i,T in enumerate(data)]
    return left[0]+right[0],max(left[1],right[1])


def pa(E,a,fun):
    # logarithmic derivative of (1+s)^(-2a) rho((1+s)/2)^E
    # is [sqrt(2) E / sqrt(1-s) - 2a] / (1+s).
    x=rt*E
    coef=[K(Q(1))]
    for n in range(1,2*(len(fun)-3)):
        val=sum((coef[n-i]*(x*Q(comb(2*i-2,i-1),4**(i-1))) for i in range(1,n+1)),K(Q(0)))
        coef.append((val-(2*a+n-1)*coef[-1])*Q(1,n))
    return sum((v*w for v,w in zip(fun[:-3],coef[1::2])),K(Q(0)))


def tests(fun,sign):
    w,u,v=fun[-3:]
    check(w>0 and u>=0 and v<=u*(L-Q(43,20)),'odd reflection threshold')
    N=2*(len(fun)-3)-1
    def action(E,a,b):
        return pa(E,a,fun)+w*(rt*E-2*b)+2*sign*(u*(rt*E-2*a)+v)
    def identity(x,y):
        return pa(Q(0),Q(1,2)+x/20,fun)-1
    def mark(x,y):
        a=Q(1,2)+x/20
        b=Q(6,5)+2*y/5
        den=6*(b-Q(1,2))*(b+1)
        p=b*(b+1)+8*b*(b-Q(1,2))
        return den*(action(b,a,b)-1)+rho2*p*(action(b+2,a,b)-1)
    def determinant(x,y):
        a=Q(1,2)+y/20
        E=3+4*x/(1-x)
        cross=u*(rt*E-2*a)+v
        return (1-x)**(N+1)*(pa(E,a,fun)*w*(rt*E-Q(16,5))-cross*cross)
    # After clearing denominators the b-degree is at most N+2.
    # E-degrees N+1 and a-degrees N also follow from the recurrence.
    return [('identity',identity,N,0),('marked',mark,N,N+2),
            ('determinant',determinant,N+1,N)]


def vector(x,y):
    """Clear x0*(D+1)*D*(4D+10) in the first three ordinary levels.
    x0=D-2 in [0,5/8], delta in [13/20,11/10].
    """
    x0=Q(5,8)*x
    D=2+x0
    delta=Q(13,20)+Q(9,20)*y
    A=(D+1-delta)**2
    B=(x0-delta)**2
    W=4*D+10
    lead=x0*(D+1)*D*W
    first=A*x0*D*W/6+B*(D+1)*D*W/12
    second=A*x0/6*(3*(D+3-delta)**2*D/10+B*W/20)+B*(D+1)*A*W/96
    return (D-L)*lead+(D+1-L)*first+(D+2-L)*second


def run(verbose=True):
    result={}
    for sign,fun in [(1,POS),(-1,NEG)]:
        for tag,fn,d,e in tests(fun,sign):
            name=str(sign)+' '+tag
            result[name]=prove(coefficients(fn,d,e))
    result['vector']=prove(coefficients(vector,7,4))
    # From level two of the marked sigma to its upward child.
    ratio0=Q(14,10)**2/Q(106,10)
    ratio2=3*Q(34,10)**2/153
    check(min(ratio0,ratio2)>Q(1,7),'marked upward ratio')
    check(2*Q(9,2)*2*354*L*Q(6,5)+2*(354*Q(11,10)+169)+Q(16,5)*740<24000,'bound')
    check(3*(Q(1414,1000))-Q(16,5)>1 and Q(1414,1000)**2<2,'radial bound')
    if verbose:
        print('All exact signs passed. Entries give leaf count and greatest depth.')
        for key,value in result.items():
            print(key,value)
    return result


if __name__=='__main__':
    run()

