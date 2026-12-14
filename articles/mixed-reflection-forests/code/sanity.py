"""Crossings, basis covariance and bad-point controls in the original auxiliary equation."""
from fractions import Fraction as Q
from check_gt import gt,compose,add,inc,rank
from rank_orbits import mat
from catalog import contents

def eye(n):
    return {(j,j):1 for j in range(n)}

def kron(a,b,d):
    return {(i*d+k,j*d+l):v*w for (i,j),v in a.items() for (k,l),w in b.items()}

def rep(n,r,lam):
    E,W=gt(n,lam)
    d=len(W)
    C={(i*d+a,j*d+b):x for (j,i),A in E.items() for (a,b),x in A.items()}
    J=kron({(i,n-r+i):1 for i in range(r)},eye(d),d)
    I=eye(n*d)
    S=sorted(contents(list(lam)+[0]*(n-len(lam))))
    return C,J,I,d,S,E

def crossings(data,t,u):
    C,J,I,d,S,E=data
    # Lagrange interpolation of the primitive reverse crossing.
    x=u-t
    y=u+t
    R={}
    for c in S:
        T=I
        for b in S:
            if b!=c:T=compose(T,add((1,C),(-b,I)))
        R=add((1,R),(prodq(Q(x-b,c-b) for b in S if b!=c),T))
    assert compose(R,add((x,I),(-1,C)))==add((prodq(x-c for c in S),I))
    return R,add((y,I),(1,C))

def prodq(seq):
    v=1
    for a in seq:v*=a
    return v

def bad(J,T,R,G):
    return add((1,compose(compose(R,J),compose(G,T))),
               (-1,compose(compose(T,G),compose(J,R))))

def expnil(E,d,k,sign=1):
    I=eye(d);T=I;out=I
    for i in range(1,k+1):
        T=add((Q(sign,i),compose(T,E)))
        out=add((1,out),(1,T))
    assert not compose(T,E)
    return out

def raw(z):
    n=z['N'];r=z['r'];lam=z['shape'];h=len(z['first'])-1
    data=rep(n,r,lam);C,J,I,d,S,E=data
    L={(n-1,0):1}
    H=expnil(E[n-1,0],d,lam[0])
    Hi=expnil(E[n-1,0],d,lam[0],-1)
    P=kron(add((1,eye(n)),(1,L)),H,d)
    Pi=kron(add((1,eye(n)),(-1,L)),Hi,d)
    assert compose(P,Pi)==I and compose(P,C)==compose(C,P)
    JJ=compose(P,compose(J,Pi))
    assert not compose(JJ,JJ) and JJ!=J
    count=negative=0; samples=list(range(-1,len(S)))
    for s,row in z['solutions'].items():
        t=Q(s)
        for u in samples:
            R,G=crossings(data,t,u)
            for j,U in row.items():
                for item in U:
                    T=kron(eye(n),mat(item),d)
                    assert not bad(J,T,R,G)
                    assert not bad(JJ,compose(P,compose(T,Pi)),R,G)
                    count+=2
        for j,U in row.items():
            if int(j)==h:continue
            for item in U:
                T=kron(eye(n),mat(item),d)
                assert any(bad(J,T,*crossings(data,t+Q(1,7),u)) for u in samples)
                negative+=1
    return dict(u=samples,degree_bound=len(S),primitive_equations=count,wrong_v_rejected=negative)

def twist(x,y,c):
    n=x['N'];r=x['r']
    data1=rep(n,r,x['shape']);data2=rep(n,r,y['shape'])
    C,J,I,d,S,E=data1
    assert data2[0]==add((1,C),(c,I)) and data2[4]==[t+c for t in S]
    for t in map(Q,x['solutions']):
        for u in range(len(S)+1):
            assert crossings(data1,t,u)==crossings(data2,t-c,u)
    assert {str(Q(t)-c):v for t,v in x['roots'].items()}==y['roots']
    return dict(columns=c,all_crossings_identical=True)

def controls(models):
    labels=['4_2_21','4_2_22','4_2_31','4_2_211','5_2_211']
    return dict(raw={k:raw(models[k]) for k in labels},
                twist=twist(models['4_2_22'],models['4_2_3311'],1))

