"""Family proof, part I. Formal jets and bounds for all omitted terms.

The two physical variables z,w are encoded by s=(z+w)-1, t=z-w.
The five normalized parameter variables range independently over [-1,1].
A separate scalar complex disk of radius R along each real direction
bounds the parameter Taylor remainder for levels below H.
"""
from fractions import Fraction as F
from math import comb
from flint import arb, arb_mat, arb_series as series, ctx
from true_jets import exact, require, angular, identity, order, add_level
from mixed import PARAM, CENTER

WIDTH = ('0.000000024', '0.00000029', '0.00000011', '0.00000058', '0.000000042')
DEG = 4
RADIUS = 2**18
Z5 = (0,)*5


def indices(p=DEG):
    return [(d-j,j) for d in range(p+1) for j in range(d+1)]


def shifted(pair):
    return pair+(0,0,0)


def unit(k):
    return tuple(int(i == k) for i in range(5))


def plus(x,y):
    return tuple(a+b for a,b in zip(x,y))


def expand_product(alpha,beta,i,j):
    """Coefficient of u^i v^j in (-u+v)^alpha (u+v)^beta."""
    return sum((-1)**l*comb(alpha,l)*comb(beta,i-l)
               for l in range(max(0,i-beta),min(i,alpha)+1))


def row_times(f, data):
    return [f*x for x in data]


def coeff(x,i):
    if isinstance(x,series):
        require(x.prec > i, 'series precision lost')
        return x[i]
    return x if i == 0 else arb(0)


def level_series(D,ell,u,v,qs,table,N,H,short=False):
    """Formal parameter jets of the finite sum. No truncation error hidden here."""
    keys = order(N)
    layer = {ell:arb(1)}
    output = [{key:arb(0) for key in keys} for q in qs]
    for n in range(H):
        E = D+n
        angular_row = [arb(0) for _ in range(N//2+1)]
        nxt = {}
        for j,x in layer.items():
            for k,c in enumerate(table[j]):
                angular_row[k] += x*c
            if n == H-1:
                continue
            w = x/(4*j+2)
            high = E+j
            st = w*(j+1)*(high+u)*(high+v)
            nxt[j+1] = nxt.get(j+1,arb(0))+st
            if j and not (short and n == 0):
                low = E-j-1
                st = w*j*(low+u)*(low+v)
                nxt[j-1] = nxt.get(j-1,arb(0))+st
        for q,jet in zip(qs,output):
            add_level(angular_row,E,q,N,jet)
        base = (n+1)*(n+2*D-2)-ell*(ell+1)
        for j,x in nxt.items():
            nxt[j] = x/(base+j*(j+1))
        layer = nxt
    fac = arb(2)**(-D)
    return [{key:x*fac for key,x in row.items()} for row in output]


def envelope(D,ell,dD,diff,N,H,short=False):
    """Return bounds for analytic parameter remainder plus real OPE remainder.

    Here |D'-D| <= dD and |u|,|v| <= diff are allowed on the large disk.
    Bounds in the two-variable Taylor coefficients include (4zw)^(-q/2)
    for |q|<=4. At the last level the geometric bound is used only for
    actual real parameters, even if the computed initial bound is larger.
    """
    low,high = D-dD,D+dD
    require(low > exact('1/2') and diff <= 1 and dD >= 0,'analytic domain')
    require(ell == 0 or low > ell+1 or (short and low == high == ell+1
            and diff == 0), 'analytic shortening')
    require(H >= 5*N and H >= 32 and H*H-30*H-34 >= 10*high*high, 'tail onset')
    layer = {ell:arb(1)}
    sums = [arb(0)]*(N+1)
    for n in range(H+1):
        total = sum(layer.values(),arb(0))
        if n == H:
            total *= 4
        else:
            total /= (RADIUS**DEG)*(RADIUS-1)
        for k in range(N+1):
            sums[k] += total
            total = total*(high+n+4+k)/(k+1)
        if n == H:
            break
        nxt = {}
        for j,x in layer.items():
            w = x/(4*j+2)
            up = high+n+j+diff
            nxt[j+1] = nxt.get(j+1,arb(0))+w*(j+1)*up*up
            if j and not (short and n == 0):
                dn = abs(D+n-j-1)+dD+diff
                nxt[j-1] = nxt.get(j-1,arb(0))+w*j*dn*dn
        base = (n+1)*(n+2*low-2)-ell*(ell+1)
        for j,x in nxt.items():
            divisor = base+j*(j+1)
            require(divisor > 0, 'pole in parameter disk')
            nxt[j] = x/divisor
        layer = nxt
    # Any harmless relative roundoff in positive quantities is included by Arb.
    scale = arb(2)**(-low)
    return {(i,k):(scale*sums[i+2*k]*comb(i+2*k,i)).upper() for i,k in order(N)}


def log_convolution(keys):
    """Multiply by -log((1+s)^2-t^2)/2 in the quotient by terms of degree > N."""
    def lc(i,k):
        if i < 0 or k < 0:
            return arb(0)
        if k == 0:
            return arb((-1)**i)/i if i else arb(0)
        return arb((-1)**i*comb(2*k+i-1,i))/(2*k)
    return arb_mat([[lc(i-j,k-l) for j,l in keys] for i,k in keys])


def select(data,keys):
    return [data[k] for k in keys]


def factor_row(g,h,norm):
    return [g*g/norm,h*h/norm,g*h/norm]


class Jets:
    def __init__(self,N,H,maxspin):
        require(ctx.cap == DEG+1 and ctx.prec >= 180,'configure Arb first')
        self.N,self.H=N,H
        self.keys=order(N)
        self.odd=[t for t in self.keys if t[0]%2]
        self.m=len(self.odd)
        self.tab=angular(N,H+max(2,maxspin))
        self.convolution=log_convolution(self.keys)
        self.center=[exact(CENTER[k]) for k in PARAM]
        self.width=[exact(x) for x in WIDTH]
        a,b,c,d,T=self.center
        ra,rb,rc,rd,rT=[x*RADIUS for x in self.width]
        self.diff=b-a+ra+rb
        require(self.diff<1 and a-ra>exact('1/2') and a+ra<exact('11/20')
                and b-rb>exact('6/5') and b+rb<exact('8/5') and c>rc and T>rT,
                'parameter disk leaves the chosen domain')
        require(2*(b+rb)<=4, 'large-disk prefactor')
        self.zero=[arb(0)]*self.m

    def formal(self,D,j,u,v,qs,short=False):
        return level_series(D,j,u,v,qs,self.tab,self.N,self.H,short)

    def upper(self,D,j,dD=0,mixed=False,short=False):
        return envelope(D,j,dD,self.diff if mixed else arb(0),self.N,self.H,short)

    def even_parts(self,D,j):
        a,b=self.center[:2]
        ha,hb=self.width[:2]
        short=(j>0 and D==j+1)
        ja,jb=self.formal(D,j,arb(0),arb(0),[2*a,2*b],short)
        J=arb_mat([[ja[k],jb[k]] for k in self.keys])
        out={}
        for m in range(DEG+1):
            out[m]=J.tolist()
            if m<DEG:
                J=self.convolution*J
                J=arb_mat([[x*(2*ha)/(m+1),y*(2*hb)/(m+1)] for x,y in J.tolist()])
        return out,self.upper(D,j,short=short)

    def even_ray(self,parts,r):
        jets,e=parts
        p,t,s=factor_row(arb(1),r,1+r*r)
        z=self.zero
        out={}
        def combine(data,include_a,include_b):
            a=[x[0] for x,k in zip(data,self.keys) if k[0]%2]
            b=[x[1] for x,k in zip(data,self.keys) if k[0]%2]
            return ((row_times(p,a) if include_a else z)
                    +(row_times(t,b) if include_b else z)+z
                    +(row_times(s,[x[0] for x in data]) if include_a else z+z))
        out[Z5]=combine(jets[0],True,True)
        for n in range(1,DEG+1):
            out[shifted((n,0))]=combine(jets[n],True,False)
            out[shifted((0,n))]=combine(jets[n],False,True)
        e1=select(e,self.odd)
        rad=row_times(p,e1)+row_times(t,e1)+z+row_times(abs(s),select(e,self.keys))
        return out,rad

    def odd_ray(self,D,j):
        a,b=self.center[:2]
        ha,hb=self.width[:2]
        de=series([b-a,1])
        (an,)=self.formal(D,j,de,-de,[a+b])
        (ar,)=self.formal(D,j,-de,-de,[a+b])
        sign=(-1)**j
        mult=arb(2)**de
        vals=[[sign*an[i,k],((-1)**(i+1))*mult*ar[i,k]] for i,k in self.keys]
        # The reflected channel is evaluated at (-s,t). Its prefactor
        # shift therefore has the conjugated convolution matrix.
        powers={}
        for alpha in range(DEG+1):
            J=arb_mat([[coeff(x,alpha),(-1)**i*coeff(y,alpha)]
                       for (x,y),(i,k) in zip(vals,self.keys)])
            for beta in range(DEG-alpha+1):
                rows=J.tolist()
                powers[alpha,beta]=([x for (x,y),(i,k) in zip(rows,self.keys) if i%2]
                      +[(-1)**i*y for (x,y),(i,k) in zip(rows,self.keys)])
                if beta+alpha < DEG:
                    J=(self.convolution*J)*(arb(1)/(beta+1))
        out={}
        for i,l in indices():
            d=i+l
            v=[arb(0)]*(3*self.m)
            for alpha in range(d+1):
                c=expand_product(alpha,d-alpha,i,l)
                if c:
                    v=[x+c*y for x,y in zip(v,powers[alpha,d-alpha])]
            out[shifted((i,l))]=self.zero+self.zero+row_times(ha**i*hb**l,v)
        e=self.upper(D,j,mixed=True)
        return out,(self.zero+self.zero+select(e,self.odd)+row_times(2,select(e,self.keys)))

    def marked_direction(self,t):
        # Evaluate (a + ha*t*zeta, b + hb*zeta); c,d,T are factored out.
        a0,b0=self.center[:2]
        ha,hb=self.width[:2]
        a=series([a0,t*ha])
        b=series([b0,hb])
        de=b-a
        z=self.zero
        def od(x):
            return select(x,self.odd)
        def allj(x):
            return select(x,self.keys)
        ia,ib=identity(2*a,self.N),identity(2*b,self.N)
        ea,eb=self.formal(b,0,arb(0),arb(0),[2*a,2*b])
        ga,gb=self.formal(arb(3),2,arb(0),arb(0),[2*a,2*b],True)
        (an,)=self.formal(a,0,de,-de,[a+b])
        (ar,)=self.formal(a,0,-de,-de,[a+b])
        mult=arb(2)**de
        return [
            od(ia)+od(ib)+z+allj(ia),
            od(ea)+z+od(an)+[(-1)**(i+1)*mult*ar[i,k] for i,k in self.keys],
            z+od(eb)+z+z+z,
            z+z+z+allj(ea),
            row_times(a*a,od(ga))+row_times(b*b,od(gb))+z+row_times(a*b,allj(ga))
        ]

    def marked_rhs(self,progress=None):
        a,b,c,d,T=self.center
        ha,hb,hc,hd,hT=self.width
        # multi-index coefficients in (c,d,T) after the two dimension variables
        factors=[{(0,0,0):arb(1)},
                 {(0,0,0):c*c,(1,0,0):2*c*hc,(2,0,0):hc*hc},
                 {(0,0,0):d*d,(0,1,0):2*d*hd,(0,2,0):hd*hd},
                 {(0,0,0):c*d,(1,0,0):hc*d,(0,1,0):hd*c,(1,1,0):hc*hd},
                 {(0,0,k):(-hT/T)**k/T for k in range(DEG+1)}]
        v=[]
        for t in range(DEG+1):
            v.append(self.marked_direction(t))
            if progress:
                progress('mark',t+1)
        out={}
        # The zeta^n coefficient is a polynomial of degree <= n in t.
        for n in range(DEG+1):
            W=arb_mat([[arb(t**j) for j in range(n+1)] for t in range(n+1)]).inv()
            for j,pol in enumerate(factors):
                data=arb_mat([[coeff(x,n) for x in v[t][j]] for t in range(n+1)])
                for i,row in enumerate((W*data).tolist()):
                    for triple,val in pol.items():
                        if sum(triple)+n>DEG:
                            continue
                        idx=(i,n-i)+triple
                        old=out.get(idx,[arb(0)]*(5*self.m))
                        out[idx]=[x-val*y for x,y in zip(old,row)]
        ra,rb,rc,rd,rT=[v*RADIUS for v in self.width]
        identity_err={(i,k):arb(comb(i+2*k,i)*comb(i+2*k+3,3))/
                         (RADIUS**DEG*(RADIUS-1)) for i,k in self.keys}
        ep=self.upper(b,0,rb)
        sg=self.upper(a,0,ra,mixed=True)
        st=self.upper(arb(3),2,short=True)
        A=a+ra
        B=b+rb
        C=c+rc
        D=d+rd
        U=T-rT
        rem=([identity_err[k]+C*C*ep[k]+A*A*st[k]/U for k in self.odd]
              +[identity_err[k]+D*D*ep[k]+B*B*st[k]/U for k in self.odd]
              +[C*C*sg[k] for k in self.odd]
              +[identity_err[k]+C*D*ep[k]+A*B*st[k]/U+2*C*C*sg[k] for k in self.keys])
        return out,rem


