"""Independent Ward jets at general gamma, explicit collisions and moment labels."""
from fractions import Fraction as F
from collections import defaultdict
from neutral_schur import partitions,content,tau
from quartic_certificate import candidate,coeff,mom
from ward_neutral_jet import zeta,mod

def zclosed(p,g):
    j=sum(p)
    return candidate(p)+4*g**4*j-g*g*(j*j+tau(p))

def main():
    count=0
    for d in (0,7):
        for g in (F(1,2),F(1,3),F(-1,7)):
            for j in range(1,8):
                for p in partitions(j):
                    assert zeta(d,j,g,F(0),F(0),p)==mod(zclosed(p,g)),(d,g,p)
                    count+=1
            print('PASS Ward jets d',d,'gamma',g,'cumulative',count,flush=True)
    for p in [(8,4,4,4,1,1,1,1),(7,7,2,2,2,2,2),(12,9,6,3,3,2,2,2,1,1,1),(12,8,8,2,2,2,2,2,2,2),(11,11,4,3,3,3,3,1,1,1,1)]:
        val,chi,W=coeff(p);assert val==candidate(p);assert 3*chi==W
        print('exact',p,'p0..5',[mom(p,r) for r in range(6)],'Z',val,'chi',chi,'W',W,flush=True)
    total=0
    for j in range(43):
        g=defaultdict(list)
        for p in partitions(j):g[tuple(mom(p,r) for r in range(1,5))].append(p)
        total+=len(partitions(j));bad=[v for v in g.values() if len(v)>1]
        if bad:print('content collision at',j,bad,flush=True)
        assert len(bad)==(0 if j<42 else 2)
    print('PASS first content-moment collision at 42, total partitions',total,flush=True)
if __name__=='__main__':main()
