"""Independent direct sparse verification of the edge-defect-nine pair."""
from edge9_certificate import A,B,GAMMA
from shifted_second_order import Laurent, matrix
from charged_pairwise import Pairwise
for sign in [1,-1]:
    for n in [10,11,12]:
        def w(R):
            return tuple(sorted(tuple((r,t if sign==1 else 2-t) for r,t in R)+
                                ((1,0 if sign==1 else 2),)*(n-sum(r for r,t in R))))
        ws=[w(A),w(B)];c=Laurent(GAMMA);M=matrix(c,ws);p=Pairwise(GAMMA)
        assert M.is_diagonal() and all(M[i,i]==p.value(w_) for i,w_ in enumerate(ws))
        print('sign',sign,'n',n,'direct difference',M[0,0]-M[1,1],flush=True);c.clear()
