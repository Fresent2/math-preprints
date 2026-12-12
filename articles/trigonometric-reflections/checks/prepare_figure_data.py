#!/usr/bin/env python3
from pathlib import Path
from math import cos,sin,pi
import json
from enumerate_orbits import candidates,orbit,exponents,crossing,action
out=[]
for N,r in [(4,2),(6,3)]:
    reps=sorted({min(e2 for e2 in orbit(e,N) if exponents(e2)==(0,)*r) for e in candidates(N,r)})
    for ind,e in enumerate(reps,1):
        pairs=[]
        for a,(j,h) in enumerate(e):
            x,y=sorted((j,h))
            for b,(k,l) in enumerate(e[a+1:],a+1):
                z,t=sorted((k,l))
                if x<z<y<t or z<x<t<y:pairs.append([a+1,b+1])
        out.append({'id':f'N{N}-r{r}-{ind}','N':N,'rank':r,'arrows_source_target':[[j+1,h+1] for j,h in e],'matrix_terms':[f'E_{{{h+1},{j+1}}}' for j,h in e],'crossing_number':crossing(e),'crossing_edge_pairs':pairs,'orbit_size':len(orbit(e,N)),'stabilizer':[{'rotation':k,'transpose':b} for k in range(N) for b in (False,True) if action(e,N,k,b)==e],'vertices':[{'label':i+1,'x':cos(pi/2-2*pi*i/N),'y':sin(pi/2-2*pi*i/N)} for i in range(N)]})
Path(__file__).with_name('figure_data.json').write_text(json.dumps(out,indent=2)+'\n')
for x in out: print(x['id'], x['matrix_terms'],'crossings',x['crossing_number'],'orbit size',x['orbit_size'])
