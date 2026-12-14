"""Produce the self-contained monochrome TikZ figure. Only for display.

Geometric subdivision is dense near reciprocal integers and near x=1/2.
The exact formulae in the theorem, not these polylines, define the regions.
"""
from math import sqrt, floor
from pathlib import Path


def boundaries(x):
    if not x:
        return 0.,0.
    m=floor(1/x)
    a=(1+sqrt(max(0.,((m+1)*x-1)/m)))/(m+1)
    b=max(0.,1-m*a)
    u=m*a**1.5+b**1.5
    l=0 if x<=.5 else a**1.5-b**1.5
    return l,u


def seq(lo,hi,n):
    return [lo+(hi-lo)*i/n for i in range(n+1)]


def generate():
    lines=[r"% Computed directly from the two moment envelopes.",
           r"\begin{tikzpicture}[font=\small,line cap=round,line join=round]",
           r"\begin{scope}[x=5.5cm,y=4.25cm]"]
    def path(cmd,points,tail=";"):
        lines.append(cmd)
        for j in range(0,len(points),4):
            lines.append("  "+" ".join(
                f"({x:.6f},{y:.6f})" for x,y in points[j:j+4]))
        lines.append("}"+tail)
    pts=set([0.]+[1/i for i in range(1,38)])
    pts.update(v*v for v in seq(0,1,102))
    pts.update(1-v*v for v in seq(0,.7,48))
    pts.update(.5+v*v/2 for v in seq(0,1,112))
    xs=sorted(pts)
    top=[(x,boundaries(x)[1]) for x in xs]
    low=[(x,boundaries(x)[0]) for x in xs if x>=.5]
    path(r"\fill[black!7] (0,0) -- (1,0) -- plot coordinates {",
        [(x,sqrt(x)) for x in xs[::-1]],' -- cycle;')
    path(r"\fill[black!22] plot coordinates {",top+low[-2::-1],' -- cycle;')
    path(r"\draw[very thin,densely dashed] plot coordinates {",[(x,sqrt(x)) for x in xs])
    path(r"\draw[line width=.62pt] plot coordinates {",top)
    path(r"\draw[line width=.62pt] plot coordinates {",low)
    lines.extend([
        r"\draw[->] (0,0)--(1.07,0) node[right] {$x$};",
        r"\draw[->] (0,0)--(0,1.09) node[above] {$|u|$};",
        r"\foreach \a/\b in {0/0,0.5/{1/2},1/1}{\draw (\a,0)--++(0,-.014) node[below] {$\b$};}",
        r"\foreach \a/\b in {0.5/{1/2},1/1}{\draw (0,\a)--++(-.012,0) node[left] {$\b$};}",
        r"\node at (.34,.26) {$\mathrm{B}$};",
        r"\node at (.805,.285) {$\mathrm{A}\setminus\mathrm{B}$};",
        r"\draw[thin,dotted] (.666667,0)--(.666667,.816497);",
        r"\fill (.666667,0) circle(1.2pt) (.666667,.816497) circle(1.2pt);",
        r"\end{scope}",r"\begin{scope}[shift={(7cm,0)},x=5.5cm,y=0.17cm]",
        r"\draw[->] (0,0)--(1.07,0) node[right] {$x$};",
        r"\draw[->] (0,0)--(0,27.25) node[above] {$10^3(\sqrt{x}-U(x))$};",
        r"\foreach \a/\b in {0/0,0.25/{1/4},0.5/{1/2},1/1}{\draw (\a,0)--++(0,-.35) node[below] {$\b$};}",
        r"\foreach \a in {10,20}{\draw (0,\a)--++(-.012,0) node[left] {$\a$};}",
        r"\draw[thin,dotted] (0,10)--(1,10) (0,20)--(1,20);"])
    gap=[(x,1000.*max(0,sqrt(x)-boundaries(x)[1])) for x in xs]
    # Sample each visible short arc rather than joining only its endpoints.
    for m in range(2,28):
        for v in seq(0,1,max(5,64//m)):
            x=(m+v*v)/(m*(m+1))
            gap.append((x,1000.*max(0,sqrt(x)-boundaries(x)[1])))
    path(r"\draw[line width=.62pt] plot coordinates {",sorted(gap))
    lines.extend([r"\foreach \a in {0.25,0.333333,0.5,1}{\fill (\a,0) circle(1.05pt);}",
                  r"\end{scope}",r"\end{tikzpicture}"])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_bytes(generate().encode('ascii'))

