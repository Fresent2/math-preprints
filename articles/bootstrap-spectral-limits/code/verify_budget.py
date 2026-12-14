"""Check a spin-two budget in the enlarged box, with no spin-two gap.
This proof uses only the first diagonal scalar crossing equation.
"""
from pathlib import Path
import argparse, json, hashlib
from math import comb
from fractions import Fraction
from flint import arb,arb_mat,ctx
from stress_polynomial import ar, bi, jets, raw, transforms, low, tail, shift, half, moments, require

ROOT=Path(__file__).resolve().parents[1]
def cols(a,v,N,w):
    # Polynomial in the normalized half width coordinate via exact interpolation.
    W=arb_mat([[ar(x)]for x in w])
    tab=[(raw(a+i*v,N)*W).tolist() for i in range(N+1)]
    rows=arb_mat([[v[0]for v in row]for row in tab])
    V=arb_mat([[ar(i)**j for j in range(N+1)]for i in range(N+1)])
    return transforms(N)*(V.inv()*rows).transpose()

def positive(M):
    return all(r[0]>sum(abs(z) for z in r[1:]) for r in M.tolist())

def pol(a,v,N,J,w):
    C=cols(a,v,N,w)
    T=tail(N,J)*C
    require(positive(T),'high spin quadrant')
    count=0
    fails=[]
    for j in range(0,J,2):
        L=low(N,j)*C
        def check(u,h):
            nonlocal count
            B=shift(N,u)*L
            if h==0:return positive(B)
            H=half(N,h)*B
            if positive(H):count+=1;return True
            if h<=ar('1/32'):return False
            return check(u,h/2) and check(u+h/2,h/2)
        x=[i for i in range(max(3,j+1),J+3) if not check(ar(i),ar(1))]
        if not check(ar(J+3),0):x.append(-1)
        if x:fails.append((j,x))
    require(not fails,('finite spin signs',fails))
    # Lower bound for primary spin two in each indicated band, using
    # (4 rho_*)^E >= (4 rho_*)^right and exact Bernstein subdivision.
    L=low(N,2)*C
    base=4*(3-2*ar(2).sqrt())
    require(base>0 and base<1,'radial base')
    for end,lbound,n in [('31/10','19/20',10),('19/4','1/5',175)]:
        for i in range(n):
            B=shift(N,3+ar(i)/100)*L
            B[0,0]-=ar(lbound)/base**(3+ar(i+1)/100)
            require(positive(half(N,ar(1)/100)*B),('band',i))
        require(3+ar(n)/100==ar(end) or (3+ar(n)/100-ar(end)).contains(0),'cover')
    return {'high_spin_coefficients':T.nrows(),'finite_segments':count,
            'terminal_rays':J//2,'spin_two_band_segments':185}

def budget(N,w):
    from param_jets import level_series,envelope,coeff as co,RADIUS,DEG
    from true_jets import angular,identity
    from flint import arb_series as series
    ctx.cap=5
    a,b,c,T=map(ar,['.518148806','1.41262528','1.05185373','.946538675'])
    ha,hb,hc,hT=(ar(x)*ar('1.14') for x in ['2.4e-8','29e-8','11e-8','4.2e-8'])
    H=180
    ang=angular(N,H+4)
    def L(row):
        return sum(ar(v)*row[d-r,r//2] for v,(d,r)in zip(w,jets(N)))
    values=[]
    for t in range(5):
        A=series([a,t*ha])
        B=series([b,hb])
        def get(d,l):
            return L(level_series(d,l,ar(0),ar(0),[2*A],ang,N,H,l>0)[0])
        values.append([L(identity(2*A,N)),get(B,0),get(ar(3),2)])
    V=arb_mat([[ar(t)**j for j in range(5)]for t in range(5)]).inv()
    e0={(d-r,r//2):ar(comb(d,r)*comb(d+3,3))/(RADIUS**4*(RADIUS-1)) for d,r in jets(N)}
    e1=envelope(b,0,hb*RADIUS,ar(0),N,H)
    e2=envelope(ar(3),2,ar(0),ar(0),N,H,True)
    results=[]
    for i,e in enumerate([e0,e1,e2]):
        Y=V*arb_mat([[co(x[i],k) for k in range(5)]for x in values])
        r=sum(abs(z) for j,row in enumerate(Y.tolist()) for k,z in enumerate(row)if j+k)
        r+=sum(abs(ar(v))*e[d-r,r//2] for v,(d,r)in zip(w,jets(N)))
        results.append(Y[0,0]+arb(0,r.upper()))
    l0,l1,l2=results
    W=-(l0+(c+arb(0,hc.upper()))**2*l1)/l2
    X=T+hT-(a-ha)**2/W
    require(l1>0 and l2>ar('.9999999'),'marked actions')
    require(W>0 and W<ar('.2837484'),'total stress weight')
    require(X<ar('.000355'),'complementary norm')
    budget=(W-(a-ha)**2/(T+hT))*l2
    require(budget<ar('.000107'),'excess action')
    require(budget/ar('19/20')<ar('.000113') and budget/ar('1/5')<ar('.000535'),'bands')
    require(all(y<ar('4.87e-18') for E in [e0,e1,e2] for y in E.values()),'jet remainders')
    error=max(y.upper() for E in [e0,e1,e2] for y in E.values())
    return {key:z.str(25) for key,z in zip(('identity','epsilon','stress','upper_weight','upper_norm','excess_action','max_remainder'),
                                             results+[W,X,budget,error])}

def checks(N):
    # Independent identities from the Fourier series of P_j(cosh u).
    n=0
    tab=moments(N)
    for j in range(45):
        for k,row in enumerate(tab):
            target=sum(Fraction(comb(2*i,i)*comb(2*j-2*i,j-i),4**j)*(j-2*i)**(2*k)
                       for i in range(j+1))
            require(sum(x*j**r for r,x in enumerate(row))==target,'Fourier moment')
            n+=1
    return n

def run():
    ctx.prec=256
    path=ROOT/'certificates'/'stress_budget.json'
    record=json.loads(path.read_text(encoding='utf8'))
    N=record['order'];J=record['start_spin'];w=record['coefficients']
    require((N,J,record['terminal_energy'])==(15,18,21),'configuration')
    require(len(w)==len(jets(N))==36 and all(type(t)==str for t in w),'functional')
    result={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'precision_bits':ctx.prec,'levels':180,'angular_checks':checks(N)}
    result.update(pol(ar('.518148806'),ar('2.4e-8')*ar('1.14'),N,J,w))
    result.update(budget(N,w))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--json',type=Path)
    opt=parser.parse_args()
    r=json.dumps(run(),indent=2)+'\n'
    if opt.json:opt.json.write_text(r,encoding='utf8')
    print(r,end='')
    print('PASS stress budget over full box and all spins')
