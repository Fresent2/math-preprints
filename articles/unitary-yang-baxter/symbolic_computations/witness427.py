"""Stand-alone exact M11 witness. This file needs only the Python standard library.

No knot table, quandle table, centralizer-orbit reduction, seed planner,
floating point calculation, or external group package is used.
Run it directly from any directory. The last test acts on the diagram's
five input colours in reverse word order, including the longitudinal product.
"""
from itertools import product
from collections import Counter
from pathlib import Path
import json

A=(1,2,3,4,5,6,7,8,9,10,0)
B=(1,2,4,6,9,0,7,5,10,8,3)
I=tuple(range(11))
WORD=(-1,2,-3,-1,-3,4,2,-3,2,4,2,-3)


def mul(x,y):
    return tuple(x[j]for j in y)


def inverse(x):
    return tuple(x.index(j)for j in I)


def power(x,n):
    r=I
    for _ in range(n):r=mul(x,r)
    return r


def group():
    G={I}
    todo=[I]
    for x in todo:
        for y in (A,B):
            h=mul(x,y)
            if h not in G:
                G.add(h)
                todo.append(h)
    return G


def check():
    G=group()
    assert len(G)==7920
    inv={x:inverse(x)for x in G}
    def plus(x,y):return mul(mul(x,y),inv[x])
    def minus(x,y):return mul(mul(inv[x],y),x)
    labels=sorted({plus(x,A)for x in G})
    ix={x:i for i,x in enumerate(labels)}
    logs={power(A,i):i for i in range(11)}
    assert len(labels)==720 and {x for x in G if plus(x,A)==A}==set(logs)
    cert=[]
    total=Counter()
    # Fix the first arc at A. Seeds are arcs 8 and 3; all other arcs
    # are forced by nine relations. The remaining three are checked.
    for j,x8 in enumerate(labels):
        x1=minus(x8,A)
        x11=minus(x1,A)
        x9=minus(A,x8)
        for k,x3 in enumerate(labels):
            x10=plus(x3,x11)
            x7=minus(x10,x8)
            x4=minus(x11,x3)
            x2=minus(x4,x1)
            x5=plus(x9,x4)
            if plus(x5,x9)!=x10:continue
            x6=minus(x2,x7)
            if plus(x7,x6)!=x5 or plus(x6,x2)!=x3:continue
            x=[A,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11]
            # Read the longitude from the twelve underpasses.
            L=I
            for t,e in [(8,-1),(4,-1),(6,1),(11,-1),(9,1),(7,-1),
                        (2,1),(10,1),(0,-1),(5,1),(3,-1),(1,1)]:
                L=mul(x[t] if e==1 else inv[x[t]],L)
            assert L in logs
            # Identify the arc reached at each input of the closed braid.
            pos=list(range(5))
            under=[0]*5
            for c in reversed(WORD):
                m=abs(c)-1
                under[pos[m+(c>0)]]+=1
                pos[m],pos[m+1]=pos[m+1],pos[m]
            u=count=0
            starts=[-1]*5
            for _ in range(5):
                assert starts[u]<0
                starts[u]=count
                count+=under[u]
                u=pos.index(u)
            assert u==0 and count==12
            inputs=[x[i%12]for i in starts]
            colours=inputs.copy()
            # Track the group element multiplying a moving frame.
            frames=[I]*5
            for c in reversed(WORD):
                m=abs(c)-1
                a,b=colours[m:m+2]
                va,vb=frames[m:m+2]
                if c>0:
                    colours[m:m+2]=[plus(a,b),a]
                    frames[m:m+2]=[mul(a,vb),va]
                else:
                    colours[m:m+2]=[b,minus(b,a)]
                    frames[m:m+2]=[vb,mul(inv[b],va)]
            assert colours==inputs
            z=I
            u=0
            for _ in range(5):
                u=pos.index(u)
                z=mul(frames[u],z)
            assert z==L and sum(1 if v>0 else -1 for v in WORD)==0
            total[logs[L]]+=1
            cert.append([j,k,logs[L]])
    rooted=[total[i]for i in range(11)]
    assert rooted==[232,0,0,0,0,22,22,0,0,11,0]
    return dict(generators=[A,B],word=WORD,group_order=len(G),colours=len(labels),
            tested=len(labels)**2,accepted=len(cert),rooted=rooted,
            exponents=[720*t for t in rooted],
            inverse_exponents=[720*rooted[-j]for j in range(11)],
            seeds_8_3_log=cert)


if __name__=='__main__':
    data=check()
    print({k:v for k,v in data.items()if k!='seeds_8_3_log'})
    dest=Path(__file__).resolve().parents[1]/'exact_certificates'/'M11_12a427.json'
    dest.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n',encoding='utf8')
