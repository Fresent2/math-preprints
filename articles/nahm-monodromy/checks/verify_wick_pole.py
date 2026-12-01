"""Exact integer arithmetic. Modes are labelled (transverse Fourier index, holomorphic mode)."""
import json


def bracket(j, m, k, n):
    """Each bracket has a factor i. The noncentral branch also carries one t."""
    current_coefficient = 2 * (j - k)
    scalar_coefficient = -k**3 if j + k == 0 and m + n == -1 else 0
    return (j + k, m + n), current_coefficient, scalar_coefficient


def double_pole_on_vacuum_pair(n):
    """Compute X_(0,1) X_(n,-1) X_(-n,-1) |vac>. The second interchange is vacuum-zero."""
    a, coeff_a, direct_scalar = bracket(0, 1, n, -1)
    assert a == (n, 0) and direct_scalar == 0
    b, coeff_b, last_scalar = bracket(*a, -n, -1)
    assert b == (0, -1)
    other, _, scalar_other = bracket(0, 1, -n, -1)
    assert other[1] >= 0 and scalar_other == 0
    # The product of the extracted i factors is -1.
    scalar, constant_label = -coeff_a*last_scalar, -coeff_a*coeff_b
    assert scalar == 2*n**4 and constant_label == 8*n**2
    return scalar, constant_label


def check(cutoff):
    scalar = other = 0
    for n in range(-cutoff, cutoff+1):
        if n:
            a,b = double_pole_on_vacuum_pair(n)
            assert a % n**2 == 0 and b % n**2 == 0
            scalar -= a//n**2
            other -= b//n**2
    assert scalar == -2*cutoff*(cutoff+1)*(2*cutoff+1)//3
    assert other == -16*cutoff
    return dict(cutoff=cutoff, t_squared_vacuum=scalar, t_cubed_constant_label=other)


def main():
    # With a holomorphic derivative on either field, the last scalar must vanish.
    for k in range(4):
        for j in range(4):
            for n in (-3, 1, 4):
                a, alpha, _ = bracket(0, 1, n, -1-k)
                _, _, beta = bracket(*a, -n, -1-j)
                assert (-alpha*beta != 0) == (k == j == 0)
    print(json.dumps({"checks":[check(n) for n in (1,2,8,32,128)],
                      "status":"exact nested-mode checks passed"}, indent=2))


if __name__ == "__main__":
    main()
