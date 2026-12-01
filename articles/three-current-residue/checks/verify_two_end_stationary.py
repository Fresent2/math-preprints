"""Exact Gaussian Wick calculation for two-end stationary difference. Python 3 stdlib."""
from fractions import Fraction
import json


def covariance_i_coefficient(end1,n,end2,m):
    # The covariance is i times this integer, in units alpha/(z-w).
    return (1 if end1 == "L" else -1)*(-m**3) if end1 == end2 and n+m == 0 else 0


def coefficient(N):
    # Explicit independent sum of both Wick matchings, keeping four end-pairs.
    signed_modes = [m for m in range(-N,N+1) if m]
    end_pairs = {}
    for i in "LR":
        for j in "LR":
            sign = 1 if i == j else -1
            val = Fraction(0)
            for n in signed_modes:
                for m in signed_modes:
                    a = covariance_i_coefficient(i,n,j,m)*covariance_i_coefficient(i,-n,j,-m)
                    b = covariance_i_coefficient(i,n,j,-m)*covariance_i_coefficient(i,-n,j,m)
                    val -= sign*Fraction(a+b, n*n*m*m)
            end_pairs[i+j] = val
    total = sum(end_pairs.values())
    assert end_pairs["LR"] == end_pairs["RL"] == 0
    assert end_pairs["LL"] == end_pairs["RR"] == 2*sum(n*n for n in signed_modes)
    assert total == 4*N*(N+1)*(2*N+1)//3
    return {k:int(v) for k,v in end_pairs.items()} | {"total":int(total)}


if __name__ == "__main__":
    print(json.dumps({str(n):coefficient(n) for n in (1,2,4,8,16)}, indent=2))
