import sympy as s
q,u,v=s.symbols('q u v',nonzero=True)
w=q-1/q

def T(N):
    M=s.zeros(N*N)
    for i in range(N):
        for j in range(N):
            idx=i*N+j
            if i==j:M[idx,idx]=q
            else:
                M[j*N+i,idx]=1
                if i>j:M[idx,idx]=w
    return M

def delta(Ku,Kv):
    n=Ku.rows;t=T(n);ident=s.eye(n*n);I=s.eye(n)
    x=u/v;y=u*v
    Bx=(1-x)*t+w*x*ident
    By=(1-y)*t+w*y*ident
    U=s.kronecker_product(I,Ku);V=s.kronecker_product(I,Kv)
    return Bx*U*By*V-V*By*U*Bx

if __name__=='__main__':
    a,b,c,d,f,g=s.symbols('a b c d f g')
    D=delta(s.Matrix([[a,f],[0,b]]),s.Matrix([[c,g],[0,d]]))
    for i in range(4):
      for j in range(4):
        e=s.factor(D[i,j]);
        if e!=0:print((i//2+1,i%2+1,j//2+1,j%2+1),e)
