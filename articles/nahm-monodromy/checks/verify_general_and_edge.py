"""Independent exact checks of principal charges and the linear-edge correction."""
from fractions import Fraction as F
from itertools import product
import json


def ghosts(heights):
    return -2 * sum(6*m*m - 6*m + 1 for m in heights)


def check_general_levels():
    cases = {
        # dim, dual Coxeter number, squared norm of rho^vee, positive-root heights
        "A1": (3, 2, F(1, 2), [1]),
        "A2": (8, 3, F(2), [1, 1, 2]),
        "A3": (15, 4, F(5), [1, 1, 1, 2, 2, 3]),
    }
    count = 0
    for d, h, norm, heights in cases.values():
        gh = ghosts(heights)
        assert gh < 0
        def central(k):
            return d*k/(k+h)-12*k*norm+gh
        for n, m in product(range(2,10), range(-15,15)):
            k = F(m, 7)
            if k in (-h, -n*h):
                continue
            assert n*central(k/n)-central(k) == (n-1)*(gh + d*k*k/((k+n*h)*(k+h)))
            count += 1
    return count


def check_edge():
    # Exact integration on each unit edge against dh is multiplication by
    # the constant slope of h. The integral of s^j on [0,1] is 1/(j+1).
    count = 0
    for f0, df, g0, dg, dh in product(range(-2, 3), repeat=5):
        f1, g1 = f0+df, g0+dg
        true_integral = dh*(f0*g0 + F(f0*dg + g0*df, 2) + F(df*dg, 3))
        interpolated_integral = dh*F(f0*g0 + f1*g1, 2)
        assert interpolated_integral-true_integral == F(df*dg*dh, 6)
        count += 1
    return count


if __name__ == "__main__":
    print(json.dumps({"principal_level_checks": check_general_levels(),
                      "edge_bubble_checks": check_edge(), "passed": True}, indent=2))
