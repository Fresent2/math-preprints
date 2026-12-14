from dp import *
def res(w):
 w=tuple(sorted(w))
 a=defaultdict(int)
 for r,u,t,_ in down(w):
  for v,x in up(u,r):
   a[v]-=2*x*t
 pairs={v:F(x*x*norm(v),(P(v,2)-P(w,2))*norm(w)) for v,x in a.items() if v!=w}
 return sum(pairs.values())
if __name__=='__main__':
 for x in range(1,13):
  print(x,res((x,)),res((x,x)),[(y,res((x,y))-res((x,))-res((y,))) for y in [1,2,3,-1,-2,-3]])

