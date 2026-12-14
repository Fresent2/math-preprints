"""Constructive finite spectrum in d=4 on the closed even-twist lattice.
The large complete homogeneous sum is truncated analytically. Only the
first 136 columns need interval arithmetic for the correction map.
"""
from verify_witnesses import Q, P, S, T, BITS, M, ROOT, dot, check, column, identity, up, down
from verify_closed import p_weight,verify as verify_graph
from verify_witnesses import enclose_centre,decimal_interval
import json
N=31
AEXT=Q(15,2)
CUTOFF=512
LOG_L=162
def verify(certificate=None,verbose=True,graph=True):
    if graph: verify_graph(verbose=False)
    cert=certificate if certificate is not None else json.loads((ROOT/"witness_closed.json").read_text(encoding="ascii"))
    check((cert["kind"],cert["N"],cert["P"])==("closed",N,P),"metadata")
    check(Q(17,16)**2/(2*(1-Q(1,640**2)))*Q(633,601)<Q(3,4),"series bound")
    B=cert["left"]
    Y=identity(N,AEXT)
    atoms=[(Q(6+2*q),l) for q in range((N+1)//2) for l in range(0,2*q+1,2)]
    m=len(atoms)
    check(len(Y)==len(B)==m and all(len(b)==m and all(type(t)==int for t in b) for b in B),"dimensions")
    mat=[column(d,l,N,AEXT) for d,l in atoms]
    center=[[(a+b)//2 for a,b in c] for c in mat]
    radius=[[(b-a+1)//2 for a,b in c] for c in mat]
    R=[sum(r) for r in zip(*radius)]
    defect=max(sum(abs((S*T if i==j else 0)-dot(row,col)) for j,col in enumerate(center))
               +dot(list(map(abs,row)),R) for i,row in enumerate(B))
    check(2*defect<S*T,"inverse defect")
    inv=Q(2*max(sum(map(abs,b)) for b in B),S)
    # |x|,|y| <=1/4 => |z|,|w| <= 5/8. rho is coefficient-positive.
    # Z(1/4)=16/25>5/8. Z(1/2)=8/9 so Q <=6*9^9 there.
    check(Q(16,25)>Q(5,8) and 6*9**9<2**32 and Q(4,3)**15<2**7,"tail constants")
    tail=Q(4**N*2**39,2**CUTOFF) # Cauchy bound on J_N(Q-Q_cut)
    L=1<<LOG_L
    trial=[dot(row,Y) for row in B]  # denominators S*T; proposed correction B y
    res=max(abs(rhs*S*T-dot(row,trial))+dot(err,map(abs,trial))
            for rhs,row,err in zip(Y,zip(*center),zip(*radius)))
    residual=Q(res,S*T*T)+L*tail
    error=inv*residual
    norm=inv*(Q(max(map(abs,Y)),T)+L*tail)
    base=[p_weight((int(d)-6-l)//2,l)/((1<<int(d))*(l+1)) for d,l in atoms]
    lower=L*min(base)-norm
    check(lower>0 and min(L*b+Q(x,S*T) for b,x in zip(base,trial))>error,"corrected weights")
    count=(CUTOFF-6)//2+1
    # For every uncorrected entry, b_k >= (k+1)^(-2) by central-binomial
    # averaging, C_k <= 4^k, B_e >=96. Here m+n=Delta-3 and m,n<=CUTOFF.
    lowall=min(lower,Q(96*L,(CUTOFF+1)**4*(1<<(3*CUTOFF))))
    def hi(w):return up(w.numerator,w.denominator.bit_length()-1)
    def lo(w):return down(w.numerator,(w.denominator-1).bit_length())
    out={"case":"closed","identity":"one","order":N,"enclosure_bits":BITS,
         "witness_bits":P,"first_omitted":M,"rows":m,"atoms":count*(count+1)//2,
         "min_Delta":6,"max_Delta":CUTOFF,"max_spin":CUTOFF-6,"log2_L":LOG_L,
         "power2_upper":{"entry_radius_on_basis":up(max(max(t) for t in radius),BITS),
             "inverse_defect":up(defect,P+BITS),"inverse_norm":hi(inv),
             "identity":up(max(map(abs,Y)),BITS),"scaled_tail":hi(tail*L),
             "centre_residual":hi(residual),"solution_error":hi(error),"correction":hi(norm)},
         "power2_lower":{"scaled_reserve":lo(L*min(base)),"scaled_corrected":lo(lower),
                         "all_scaled":lo(lowall)}}
    # At the centre Q=(1+1/16+1/256). Tail is positive and costs
    # <= 2^32 * 2^-CUTOFF before scaling. The trial shift is signed.
    cl,cu=enclose_centre(atoms,N,AEXT,[Q(x,S*T) for x in trial],error,m)
    q0=Q(273,256)
    low_M=1+L*(q0-Q(2**32,2**CUTOFF))+cl
    high_M=1+L*q0+cu
    check(L<low_M<=high_M<2*L,"closed central mass")
    out["central_mass_divided_by_L"]=decimal_interval(low_M/L,high_M/L,30)
    if verbose: print(json.dumps(out,sort_keys=True))
    return out
if __name__=="__main__":verify()

